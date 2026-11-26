from pathlib import Path
import random
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from sklearn.model_selection import train_test_split

NAME = 'Navneet Kumar'
ROLL_NUMBER = 'M26ECC006'
SEED = int(''.join(c for c in ROLL_NUMBER if c.isdigit()))
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
DATA = ROOT / 'data'
OUT.mkdir(exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 128
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
PERMUTATION = np.random.default_rng(SEED + 31).permutation(1024)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_split():
    base = datasets.CIFAR10(root=str(DATA), train=True, download=True)
    path = OUT / 'cifar_split.npz'
    if path.exists():
        saved = np.load(path)
        if 'seed' in saved and int(saved['seed']) != SEED:
            raise ValueError('Saved split seed does not match the roll-number seed.')
        train_ids, val_ids = saved['train_ids'], saved['val_ids']
    else:
        ids = np.arange(len(base))
        train_ids, val_ids = train_test_split(
            ids, test_size=5000, stratify=base.targets, random_state=SEED
        )
        train_ids, val_ids = np.sort(train_ids), np.sort(val_ids)
        np.savez(path, train_ids=train_ids, val_ids=val_ids, seed=SEED)
    assert len(train_ids) == 45000 and len(val_ids) == 5000
    assert np.intersect1d(train_ids, val_ids).size == 0
    assert np.array_equal(np.bincount(np.array(base.targets)[train_ids]), np.full(10, 4500))
    assert np.array_equal(np.bincount(np.array(base.targets)[val_ids]), np.full(10, 500))
    return base, train_ids, val_ids


class CIFARView(Dataset):
    def __init__(self, base, ids, mode='clean', target_labels=None):
        self.base = base
        self.ids = np.asarray(ids)
        self.mode = mode
        self.target_labels = target_labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image, label = self.base[int(self.ids[index])]
        if self.mode == 'augment':
            image = TF.pad(image, padding=4, fill=0)
            top, left, height, width = transforms.RandomCrop.get_params(image, (32, 32))
            image = TF.crop(image, top, left, height, width)
        x = TF.to_tensor(image)
        if self.mode == 'shift':
            moved = torch.zeros_like(x)
            moved[:, :, 3:] = x[:, :, :-3]
            x = moved
        elif self.mode == 'permute':
            x = x.flatten(1)[:, PERMUTATION].reshape(3, 32, 32)
        elif self.mode == 'grayscale':
            gray = x[0] * .299 + x[1] * .587 + x[2] * .114
            x = gray.unsqueeze(0).repeat(3, 1, 1)
        elif self.mode == 'occlusion':
            x[:, 10:22, 10:22] = .5
        if self.target_labels is not None:
            label = int(self.target_labels[index])
        return x, int(label)


def get_test():
    return datasets.CIFAR10(root=str(DATA), train=False, download=True)


def loader(dataset, shuffle=False, batch_size=BATCH_SIZE):
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0,
                      pin_memory=(DEVICE.type == 'cuda'))


def num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLP(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(3072, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10)
        )

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.features(x))


class ConvAE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, channels, 1)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, 64, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid()
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encode(x))


class AutoencoderView(Dataset):
    def __init__(self, base, ids, noise=0, fixed=False):
        self.base = base
        self.ids = np.asarray(ids)
        self.noise = noise
        self.fixed = fixed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        original_id = int(self.ids[index])
        image, label = self.base[original_id]
        clean = TF.to_tensor(image)
        noisy = clean.clone()
        if self.noise:
            if self.fixed:
                generator = torch.Generator().manual_seed(SEED + 1000003 * original_id)
                noise = torch.randn(clean.shape, generator=generator)
            else:
                noise = torch.randn_like(clean)
            noisy = (clean + self.noise * noise).clamp(0, 1)
        return noisy, clean, int(label)


def run_classifier_epoch(model, data_loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = total = 0
    for images, labels in data_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


def train_classifier(factory, name, train_data, val_data, epochs=20, lr=.001):
    set_seed()
    model = factory().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = loader(train_data, shuffle=True)
    val_loader = loader(val_data)
    rows = []
    best_loss = float('inf')
    best_state = None
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_classifier_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_classifier_epoch(model, val_loader)
        rows.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                         val_loss=val_loss, val_acc=val_acc))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
        print(f'{name}: {epoch:02d}/{epochs} train={train_acc:.3f} val={val_acc:.3f}')
    model.load_state_dict(best_state)
    history = pd.DataFrame(rows)
    history.to_csv(OUT / f'{name}_history.csv', index=False)
    torch.save(model.cpu().state_dict(), OUT / f'{name}.pt')
    return model.to(DEVICE), history


def load_classifier(factory, name):
    path = OUT / f'{name}.pt'
    if not path.exists():
        raise FileNotFoundError(f'{path.name} not found. Run the earlier notebook first.')
    model = factory()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def predict(model, data_loader):
    model.eval()
    truths, preds, confs = [], [], []
    with torch.inference_mode():
        for images, labels in data_loader:
            probabilities = model(images.to(DEVICE)).softmax(dim=1).cpu()
            conf, pred = probabilities.max(1)
            truths.extend(labels.numpy())
            preds.extend(pred.numpy())
            confs.extend(conf.numpy())
    return np.asarray(truths), np.asarray(preds), np.asarray(confs)


def class_metrics(model, data_loader):
    truth, pred, conf = predict(model, data_loader)
    incorrect = pred != truth
    return dict(accuracy=float((pred == truth).mean()), error=float(incorrect.mean()),
                mean_confidence=float(conf.mean()),
                error_confidence=float(conf[incorrect].mean()) if incorrect.any() else np.nan)


def plot_class_history(runs, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for title, history in runs.items():
        axes[0].plot(history.epoch, history.train_acc, label=f'{title} train')
        axes[0].plot(history.epoch, history.val_acc, '--', label=f'{title} val')
        axes[1].plot(history.epoch, history.train_loss, label=f'{title} train')
        axes[1].plot(history.epoch, history.val_loss, '--', label=f'{title} val')
    axes[0].set(xlabel='Epoch', ylabel='Accuracy', title='Accuracy')
    axes[1].set(xlabel='Epoch', ylabel='Loss', title='Loss')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.show()


def train_ae(channels, name, train_data, val_data, epochs=20):
    set_seed()
    model = ConvAE(channels).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    train_loader = loader(train_data, shuffle=True)
    val_loader = loader(val_data)
    rows = []
    best_loss, best_state = float('inf'), None
    for epoch in range(1, epochs + 1):
        losses = {}
        for part, batches in [('train', train_loader), ('val', val_loader)]:
            training = part == 'train'
            model.train(training)
            loss_sum = count = 0
            for noisy, clean, _ in batches:
                noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
                with torch.set_grad_enabled(training):
                    reconstructed = model(noisy)
                    loss = F.mse_loss(reconstructed, clean)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                loss_sum += loss.item() * len(clean)
                count += len(clean)
            losses[part] = loss_sum / count
        rows.append(dict(epoch=epoch, train_mse=losses['train'], val_mse=losses['val']))
        if losses['val'] < best_loss:
            best_loss = losses['val']
            best_state = copy.deepcopy(model.state_dict())
        print(f'{name}: {epoch:02d}/{epochs} train={losses["train"]:.5f} val={losses["val"]:.5f}')
    model.load_state_dict(best_state)
    history = pd.DataFrame(rows)
    history.to_csv(OUT / f'{name}_history.csv', index=False)
    torch.save(model.cpu().state_dict(), OUT / f'{name}.pt')
    return model.to(DEVICE), history


def load_ae(channels, name):
    path = OUT / f'{name}.pt'
    if not path.exists():
        raise FileNotFoundError(f'{path.name} not found. Run Q3 first.')
    model = ConvAE(channels)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def extract_features(model, data_loader, encoder=False):
    model.eval()
    all_x, all_y = [], []
    with torch.inference_mode():
        for images, labels in data_loader:
            if encoder:
                features = model.encode(images.to(DEVICE))
            else:
                features = model.features(images.to(DEVICE))
            all_x.append(features.flatten(1).cpu().numpy())
            all_y.append(labels.numpy())
    return np.concatenate(all_x), np.concatenate(all_y)


def evaluate_denoising(cnn, clean_ae, denoise_ae, data_loader, examples=False):
    for model in [cnn, clean_ae, denoise_ae]:
        model.eval()
    names = ['clean_image', 'noisy_image', 'clean_ae', 'denoising_ae']
    totals = {name: dict(sqerr=0., correct=0, confidence=0.) for name in names}
    count = 0
    sample = None
    with torch.inference_mode():
        for noisy, clean, labels in data_loader:
            clean, noisy = clean.to(DEVICE), noisy.to(DEVICE)
            images = dict(clean_image=clean, noisy_image=noisy,
                          clean_ae=clean_ae(noisy), denoising_ae=denoise_ae(noisy))
            labels = labels.to(DEVICE)
            for name, x in images.items():
                logits = cnn(x)
                confidence, prediction = logits.softmax(dim=1).max(1)
                totals[name]['correct'] += int((prediction == labels).sum().item())
                totals[name]['confidence'] += confidence.sum().item()
                totals[name]['sqerr'] += F.mse_loss(x, clean, reduction='sum').item()
            count += len(labels)
            if examples and sample is None:
                sample = [images[name][:6].cpu() for name in names]
    table = pd.DataFrame([
        dict(condition=name, mse=totals[name]['sqerr'] / (count * 3 * 32 * 32),
             accuracy=totals[name]['correct'] / count,
             mean_confidence=totals[name]['confidence'] / count)
        for name in names
    ])
    return table, sample


def plot_reconstructions(sample, name):
    fig, axes = plt.subplots(4, 6, figsize=(11, 7))
    for i, row in enumerate(sample):
        for j, pic in enumerate(row):
            axes[i, j].imshow(pic.permute(1, 2, 0).clamp(0, 1))
            axes[i, j].axis('off')
        axes[i, 0].set_ylabel(['Clean', 'Noisy', 'Clean AE', 'Denoising AE'][i])
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.show()
