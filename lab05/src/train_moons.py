"""Lab 5, part 5: tiny 2-8-1 network on make_moons, PyTorch baseline.

The PyTorch side is complete. The custom Value-based trainer is yours:
implement train_custom() and add its results to the payload in main().

Run from lab05/ with:  python src/train_moons.py
"""
import platform

import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from bench_utils import median_time, save_result

SEED = 0
EPOCHS = 200
LR = 0.1
RUNS = 5


def load_data():
    """make_moons split. The 75/25 split is my choice; the lab does not specify one."""
    X, y = make_moons(n_samples=400, noise=0.2, random_state=SEED)
    return train_test_split(X, y, test_size=0.25, random_state=SEED)


def build_torch_model() -> nn.Module:
    # Hidden activation is ReLU here. The lab only says "sigmoid" and "BCE",
    # so confirm this with the spec.
    return nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())


def train_torch(X, y, epochs: int = EPOCHS, lr: float = LR, seed: int = SEED) -> nn.Module:
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    model = build_torch_model()
    loss_fn = nn.BCELoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        opt.step()
    return model


def evaluate_torch(model: nn.Module, X, y) -> dict:
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        p = model(Xt)
        bce = nn.BCELoss()(p, yt).item()
        acc = ((p > 0.5).float() == yt).float().mean().item()
    return {"bce": bce, "accuracy": acc}


def train_custom(X, y, epochs: int = EPOCHS, lr: float = LR, seed: int = SEED):
    """TODO (you): 2-8-1 net built from autograd.Value, sigmoid output, BCE loss, plain SGD.

    Return the trained parameters in a form your evaluation code can use.
    For a fair speed comparison, start from the same initial weights as PyTorch
    (e.g. copy them out of build_torch_model() after torch.manual_seed(SEED)).
    """
    raise NotImplementedError("implement with your Value engine")


def main() -> None:
    X_tr, X_te, y_tr, y_te = load_data()

    t_torch = median_time(lambda: train_torch(X_tr, y_tr), runs=RUNS, warmup=1)
    model = train_torch(X_tr, y_tr)

    payload = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data": {"n_train": len(X_tr), "n_test": len(X_te), "seed": SEED},
        "hyper": {"epochs": EPOCHS, "lr": LR, "runs": RUNS},
        "pytorch": {
            "train_median_s": t_torch,
            "train": evaluate_torch(model, X_tr, y_tr),
            "test": evaluate_torch(model, X_te, y_te),
        },
        # TODO (you): payload["custom"] = {...} with the same fields as "pytorch"
    }
    path = save_result("train_moons", payload)

    print(f"PyTorch median train time: {t_torch:.3f}s over {RUNS} runs")
    print(f"test accuracy: {payload['pytorch']['test']['accuracy']:.3f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
