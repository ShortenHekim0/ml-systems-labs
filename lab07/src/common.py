import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

SEED = 42
BATCH_SIZE = 128
LR = 1e-3
FT_LR = 5e-4
BASELINE_EPOCHS = 10
STUDENT_EPOCHS = 10
FINETUNE_EPOCHS = 3
TEMPERATURE = 4.0
ALPHA = 0.5
# Energy is only an estimate: latency x an assumed average CPU power (edit for your laptop).
CPU_POWER_W = 15.0

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = DATA_DIR / "lab07_models"  # inside data/, which is git-ignored
RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- data
def load_data():
    """Fashion-MNIST as tensors. Same preprocessing as ToTensor() + Normalize((0.2860,), (0.3530,)).
    Official train set is split 55k train / 5k validation, official 10k test set."""
    train_full = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    test = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)

    def prep(images):
        return ((images.float() / 255.0 - 0.2860) / 0.3530).unsqueeze(1)

    X, y = prep(train_full.data), train_full.targets.long()
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(X.shape[0], generator=gen)
    tr, va = perm[:55000], perm[55000:]
    return {
        "X_train": X[tr], "y_train": y[tr],
        "X_val": X[va], "y_val": y[va],
        "X_test": prep(test.data), "y_test": test.targets.long(),
    }


# ---------------------------------------------------------------- models
class CNN(nn.Module):
    """conv-pool-conv-pool-conv-fc-fc. Widths (c1, c2, c3, fc) set the size of the model."""

    def __init__(self, c1=32, c2=64, c3=128, fc=144):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, fc)
        self.fc2 = nn.Linear(fc, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))  # 14 -> 7
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)

    def widths(self):
        return (self.conv1.out_channels, self.conv2.out_channels, self.conv3.out_channels, self.fc1.out_features)


def baseline_cnn():  # about 1.0M parameters
    return CNN(32, 64, 128, 144)


def student_cnn():  # about 99k parameters
    return CNN(16, 32, 64, 24)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero_params(model):
    return int(sum((p != 0).sum().item() for p in model.parameters()))


def prunable_weights(model):
    """All weight tensors (conv and linear). Biases are not pruned."""
    return [(n, p) for n, p in model.named_parameters() if n.endswith("weight")]


def weight_sparsity(model):
    total = sum(p.numel() for _, p in prunable_weights(model))
    zeros = sum((p == 0).sum().item() for _, p in prunable_weights(model))
    return zeros / total


def save_model(name, model):
    torch.save({"widths": model.widths(), "state_dict": model.state_dict()}, MODELS_DIR / f"{name}.pt")


def load_model(name):
    blob = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu")
    model = CNN(*blob["widths"])
    model.load_state_dict(blob["state_dict"])
    return model


# ---------------------------------------------------------------- training and evaluation
@torch.no_grad()
def predict_logits(model, X, batch=1000):
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, X.shape[0], batch)])


def evaluate(model, X, y):
    logits = predict_logits(model, X)
    return (logits.argmax(dim=1) == y).float().mean().item()


def train(model, data, epochs, lr, seed=SEED, masks=None, teacher_logits=None, name=""):
    """Adam training. With masks: gradients and weights of pruned positions stay at zero.
    With teacher_logits: loss = alpha*CE + (1-alpha)*T^2*KL (knowledge distillation)."""
    params = dict(model.named_parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = data["X_train"].shape[0]
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total, count = 0.0, 0
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb, yb = data["X_train"][idx], data["y_train"][idx]
            out = model(xb)
            ce = F.cross_entropy(out, yb)
            if teacher_logits is None:
                loss = ce
            else:
                T = TEMPERATURE
                kd = F.kl_div(
                    F.log_softmax(out / T, dim=1),
                    F.softmax(teacher_logits[idx] / T, dim=1),
                    reduction="batchmean",
                ) * (T * T)
                loss = ALPHA * ce + (1.0 - ALPHA) * kd
            opt.zero_grad()
            loss.backward()
            if masks is not None:
                for pname, mask in masks.items():
                    params[pname].grad.mul_(mask)
            opt.step()
            if masks is not None:
                with torch.no_grad():
                    for pname, mask in masks.items():
                        params[pname].mul_(mask)
            total += loss.item() * yb.shape[0]
            count += yb.shape[0]
        val_acc = evaluate(model, data["X_val"], data["y_val"])
        log.append({"model": name, "epoch": epoch, "train_loss": round(total / count, 4), "val_accuracy": round(val_acc, 4)})
        print(f"{name} epoch {epoch}/{epochs} loss {total / count:.4f} val acc {val_acc:.4f}", flush=True)
    return log


# ---------------------------------------------------------------- cost measurements
def median_ms(fn, runs, warmup=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def median_latency_ms(model, batch, runs):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)

    def run():
        with torch.no_grad():
            model(x)

    return median_ms(run, runs)


def macs(model):
    """Multiply-accumulates for one image. Returns (dense MACs, effective MACs that skip zero weights)."""
    positions = {"conv1": 28 * 28, "conv2": 14 * 14, "conv3": 7 * 7, "fc1": 1, "fc2": 1}
    dense, effective = 0, 0
    for name, pos in positions.items():
        w = getattr(model, name).weight
        dense += w.numel() * pos
        effective += int((w != 0).sum().item()) * pos
    return dense, effective


def file_kb(path):
    return round(os.path.getsize(path) / 1024.0, 1)
