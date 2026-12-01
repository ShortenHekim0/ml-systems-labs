"""Shared helpers for Lab 6: config handling, seeding, data, model, train/eval loops."""
import os
import random
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader, Subset

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


# ------------------------------------------------------------------ config
def load_config(path, overrides=None):
    """Load a YAML file and apply 'a.b.c=value' overrides (value is parsed as YAML)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


# -------------------------------------------------------------------- seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


# -------------------------------------------------------------------- data
def make_loaders(cfg):
    d = cfg["data"]
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    if d["dataset"] == "fake":  # tiny random data, only for smoke tests
        def fake(tf, n, offset):
            return torchvision.datasets.FakeData(size=n, image_size=(3, 32, 32), num_classes=100,
                                                 transform=tf, random_offset=offset)
        full_train, full_eval, test = fake(train_tf, 2000, 0), fake(eval_tf, 2000, 0), fake(eval_tf, 500, 1)
    else:
        def cifar(train, tf):
            return torchvision.datasets.CIFAR100(d["root"], train=train, download=True, transform=tf)
        full_train, full_eval, test = cifar(True, train_tf), cifar(True, eval_tf), cifar(False, eval_tf)

    # fixed split: same train/val indices for every run with the same seed
    g = torch.Generator().manual_seed(cfg["seed"])
    perm = torch.randperm(len(full_train), generator=g).tolist()
    val_size = min(d["val_size"], len(full_train) // 5)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    if d.get("subset"):
        train_idx = train_idx[: d["subset"]]
    train_ds, val_ds = Subset(full_train, train_idx), Subset(full_eval, val_idx)

    nw = d["num_workers"]
    shuffle_gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True, generator=shuffle_gen,
                              drop_last=True, num_workers=nw, worker_init_fn=seed_worker,
                              persistent_workers=nw > 0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


# ------------------------------------------------------------------- model
class SmallCNN(nn.Module):
    """3 x (conv-BN-ReLU-maxpool) + linear head. About 0.8M parameters at width=64."""

    def __init__(self, num_classes=100, width=64, dropout=0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(4 * width * 4 * 4, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg):
    m = cfg["model"]
    if m["name"] == "small_cnn":
        return SmallCNN(m["num_classes"], m["width"], m["dropout"])
    # TODO: add your Lab 3 model here, e.g.  if m["name"] == "lab3": return Lab3Net(...)
    raise ValueError(f"unknown model: {m['name']}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------ memory probe
class MemTracker:
    """Peak memory: CUDA allocator peak on GPU, otherwise peak RSS of this process + its
    DataLoader workers (sampled every few iterations, so it is a close lower bound)."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.proc = psutil.Process(os.getpid())
        self.peak = 0.0
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        rss = self.proc.memory_info().rss
        for c in self.proc.children(recursive=True):
            try:
                rss += c.memory_info().rss
            except psutil.Error:
                pass
        self.peak = max(self.peak, rss / 2**20)

    def peak_mb(self):
        return torch.cuda.max_memory_allocated() / 2**20 if self.cuda else self.peak


# ---------------------------------------------------------- train / evaluate
def train_one_epoch(model, loader, criterion, optimizer, device, accum_steps, mem):
    """One epoch with optional gradient accumulation.

    The loss of each micro-batch is divided by accum_steps so the summed gradient equals the
    gradient of the mean loss over the effective batch. If len(loader) is not divisible by
    accum_steps, the last incomplete group is discarded (its gradients are zeroed next epoch).
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, correct, seen, data_wait = 0.0, 0, 0, 0.0
    it = iter(loader)
    start = time.perf_counter()
    for i in range(len(loader)):
        t0 = time.perf_counter()
        x, y = next(it)
        data_wait += time.perf_counter() - t0
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        (loss / accum_steps).backward()
        if (i + 1) % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        seen += y.size(0)
        if i % 5 == 0:
            mem.sample()
    elapsed = time.perf_counter() - start
    mem.sample()
    return {"train_loss": loss_sum / seen, "train_acc": correct / seen, "epoch_time": elapsed,
            "throughput": seen / elapsed, "data_wait_frac": data_wait / elapsed,
            "peak_mem_mb": mem.peak_mb()}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        seen += y.size(0)
    return {"loss": loss_sum / seen, "acc": correct / seen}
