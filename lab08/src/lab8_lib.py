"""Shared helpers for Lab 8. Reuses the Lab 7 code (common.py) and the saved Lab 7 models."""
import copy
import platform
import sys
from pathlib import Path

import torch
from torch import nn
from torch.ao.quantization import (DeQuantStub, QuantStub, convert, fuse_modules, get_default_qconfig,
                                   prepare, quantize_dynamic)

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
LAB7_SRC = ROOT / "lab07" / "src"
sys.path.insert(0, str(LAB7_SRC))

from common import (MODELS_DIR, SEED, count_params, evaluate, load_data, load_model,  # noqa: E402
                    median_latency_ms, md_table, set_seeds)

RESULTS = LAB_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
ONNX_DIR = MODELS_DIR  # inside data/, which is git-ignored
CALIB_SIZE = 500


def pick_backend():
    """fbgemm for Intel/AMD, qnnpack for Apple Silicon (arm). Falls back to what the build supports."""
    supported = torch.backends.quantized.supported_engines
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    wanted = "qnnpack" if is_arm else "fbgemm"
    if wanted not in supported:
        wanted = next(e for e in supported if e != "none")
    torch.backends.quantized.engine = wanted
    return wanted


def model_size_kb(model):
    """Size of the saved state_dict in KB (works for float and quantized models)."""
    tmp = MODELS_DIR / "_tmp_size.pt"
    torch.save(model.state_dict(), tmp)
    size = round(tmp.stat().st_size / 1024.0, 1)
    tmp.unlink()
    return size


# ---------------------------------------------------------------- dynamic quantization
def make_dynamic(model):
    """Post-training dynamic quantization. Only nn.Linear layers are supported here (conv stays float)."""
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


# ---------------------------------------------------------------- static quantization
class QCNN(nn.Module):
    """Eager-mode twin of the Lab 7 CNN with explicit ReLU modules and quant/dequant stubs."""

    def __init__(self, src):
        super().__init__()
        self.quant = QuantStub()
        self.conv1, self.conv2, self.conv3 = src.conv1, src.conv2, src.conv3
        self.fc1, self.fc2 = src.fc1, src.fc2
        self.pool = nn.MaxPool2d(2)
        self.relu1, self.relu2, self.relu3, self.relu4 = nn.ReLU(), nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.pool(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.fc1(x.flatten(1)))
        x = self.fc2(x)
        return self.dequant(x)


def calibration_batch(data, n=CALIB_SIZE, seed=SEED):
    """n random training images (fixed seed so the result is reproducible)."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(data["X_train"].shape[0], generator=gen)[:n]
    return data["X_train"][idx]


def make_static(model, calib_x, backend):
    qm = QCNN(copy.deepcopy(model)).eval()
    qm = fuse_modules(qm, [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]])
    qm.qconfig = get_default_qconfig(backend)
    prepare(qm, inplace=True)
    with torch.no_grad():
        for i in range(0, calib_x.shape[0], 100):
            qm(calib_x[i:i + 100])  # observers record activation ranges
    convert(qm, inplace=True)
    return qm


def measure(name, model, data):
    """One row of the results table: accuracy, size, latency."""
    return {
        "variant": name,
        "test_accuracy": round(evaluate(model, data["X_test"], data["y_test"]), 4),
        "size_kb": model_size_kb(model),
        "latency_batch1_ms": round(median_latency_ms(model, 1, 100), 4),
        "latency_batch128_ms": round(median_latency_ms(model, 128, 20), 4),
    }
