"""Lab 5, part 6: eager vs compiled/traced execution, tensor metadata,
and the cost of a non-contiguous view. Pure PyTorch, no custom engine needed.

Run from lab05/ with:  python src/compile_bench.py
"""
import platform
import time

import torch
import torch.fx
import torch.nn as nn

from bench_utils import RESULTS_DIR, median_time, save_result

RUNS = 5
WARMUP = 3
torch.manual_seed(0)


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 1), nn.Sigmoid(),
    )


def describe(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "stride": list(t.stride()),
        "is_contiguous": t.is_contiguous(),
    }


def build_fast(model: nn.Module, example: torch.Tensor):
    """Return (callable, backend label, first-call seconds).

    Tries torch.compile first. If that fails on this machine, falls back to
    torch.jit.trace and records the reason in the label.
    """
    t0 = time.perf_counter()
    try:
        compiled = torch.compile(model)
        compiled(example)  # first call triggers compilation
        return compiled, "torch.compile", time.perf_counter() - t0
    except Exception as exc:
        first_line = (str(exc).splitlines() or [""])[0][:200]
        reason = f"{type(exc).__name__}: {first_line}"
        t0 = time.perf_counter()
        traced = torch.jit.trace(model, example)
        traced(example)
        label = f"torch.jit.trace (torch.compile failed: {reason})"
        return traced, label, time.perf_counter() - t0


def bench_eager_vs_fast() -> dict:
    model = build_model().eval()
    x = torch.randn(4096, 2)

    with torch.no_grad():
        fast, backend, first_call_s = build_fast(model, x)
        t_eager = median_time(lambda: model(x), runs=RUNS, warmup=WARMUP)
        t_fast = median_time(lambda: fast(x), runs=RUNS, warmup=WARMUP)
        out_eager = model(x)
        out_fast = fast(x)
        max_diff = (out_eager - out_fast).abs().max().item()

    RESULTS_DIR.mkdir(exist_ok=True)
    graph_path = RESULTS_DIR / "model_graph_fx.txt"
    graph_path.write_text(str(torch.fx.symbolic_trace(model).graph), encoding="utf-8")

    return {
        "backend": backend,
        "first_call_s": first_call_s,
        "input": describe(x),
        "output": describe(out_eager),
        "eager_median_s": t_eager,
        "fast_median_s": t_fast,
        "speedup_eager_over_fast": t_eager / t_fast,
        "max_abs_output_diff": max_diff,
        "graph_file": graph_path.name,
    }


def bench_noncontiguous() -> dict:
    n = 2048
    base = torch.randn(n, n)
    contig = base.t().contiguous()  # same logical values, row-major storage
    noncontig = base.t()            # transposed view: same values, swapped strides
    assert torch.equal(contig, noncontig)

    ops = {
        "elementwise_mul_add": lambda t: t * 2.0 + 1.0,
        "sum_dim1": lambda t: t.sum(dim=1),
    }
    results = {}
    with torch.no_grad():
        for name, op in ops.items():
            t_c = median_time(lambda: op(contig), runs=RUNS, warmup=WARMUP)
            t_nc = median_time(lambda: op(noncontig), runs=RUNS, warmup=WARMUP)
            results[name] = {
                "contiguous_median_s": t_c,
                "non_contiguous_median_s": t_nc,
                "ratio_nc_over_c": t_nc / t_c,
            }
        results["copy_noncontiguous_to_contiguous_s"] = median_time(
            lambda: noncontig.contiguous(), runs=RUNS, warmup=WARMUP
        )
    results["input_contiguous"] = describe(contig)
    results["input_non_contiguous"] = describe(noncontig)
    return results


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "runs": RUNS,
        "warmup": WARMUP,
        "eager_vs_fast": bench_eager_vs_fast(),
        "non_contiguous": bench_noncontiguous(),
    }
    path = save_result("compile_bench", payload)

    ef = payload["eager_vs_fast"]
    print(f"backend: {ef['backend']}")
    print(f"first call: {ef['first_call_s']:.3f}s")
    print(
        f"eager {ef['eager_median_s']:.6f}s  fast {ef['fast_median_s']:.6f}s  "
        f"max output diff {ef['max_abs_output_diff']:.2e}"
    )
    for name in ("elementwise_mul_add", "sum_dim1"):
        r = payload["non_contiguous"][name]
        print(f"{name}: non-contiguous / contiguous = {r['ratio_nc_over_c']:.2f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
