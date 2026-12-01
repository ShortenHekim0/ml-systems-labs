"""Lab 5, part 4: check gradients of ((a*b + c)**2).relu().sum()

Reference gradients: PyTorch autograd in float64, central finite differences,
and the closed-form derivative. Your engine goes in custom_grads().

Run from lab05/ with:  python src/check_grads.py
"""
import platform

import torch

from bench_utils import save_result

# Input values are my choice; the lab does not specify them.
# Use the same a, b, c for your engine and for PyTorch.
A, B, C = 2.0, -3.0, 1.5
EPS = 1e-6
TOL = 1e-6


def forward_float(a: float, b: float, c: float) -> float:
    z = (a * b + c) ** 2
    return max(z, 0.0)  # relu; .sum() over a single scalar is the identity


def numerical_grads(fn, args, eps: float = EPS):
    """Central finite differences, one argument at a time."""
    grads = []
    for i in range(len(args)):
        hi, lo = list(args), list(args)
        hi[i] += eps
        lo[i] -= eps
        grads.append((fn(*hi) - fn(*lo)) / (2 * eps))
    return grads


def analytic_grads(a: float, b: float, c: float):
    """Closed form for (a*b + c)**2: d/da = 2w*b, d/db = 2w*a, d/dc = 2w, with w = a*b + c."""
    w = a * b + c
    return [2 * w * b, 2 * w * a, 2 * w]


def torch_reference():
    a = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(C, dtype=torch.float64, requires_grad=True)
    out = ((a * b + c) ** 2).relu().sum()
    out.backward()
    return out.item(), [a.grad.item(), b.grad.item(), c.grad.item()]


def custom_grads():
    """TODO (you): build ((a*b + c)**2).relu().sum() with autograd.Value,
    call backward(), and return (forward_value, [da, db, dc]) as Python floats."""
    raise NotImplementedError("implement with your Value engine")


def max_abs_diff(xs, ys) -> float:
    return max(abs(x - y) for x, y in zip(xs, ys))


def main() -> None:
    t_val, t_grads = torch_reference()
    n_grads = numerical_grads(forward_float, [A, B, C])
    a_grads = analytic_grads(A, B, C)

    payload = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "inputs": {"a": A, "b": B, "c": C},
        "forward": {"pytorch": t_val, "numerical": forward_float(A, B, C)},
        "grads": {"pytorch": t_grads, "numerical": n_grads, "analytic": a_grads},
        "max_abs_diff": {
            "pytorch_vs_numerical": max_abs_diff(t_grads, n_grads),
            "pytorch_vs_analytic": max_abs_diff(t_grads, a_grads),
        },
        "tolerance": TOL,
        # TODO (you): payload["custom"] = {"forward": ..., "grads": [...]}
        #             payload["max_abs_diff"]["custom_vs_pytorch"] = ...
    }
    path = save_result("check_grads", payload)

    print(f"PyTorch:   {t_grads}")
    print(f"numerical: {n_grads}")
    print(f"max |PyTorch - numerical| = {payload['max_abs_diff']['pytorch_vs_numerical']:.2e}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
