import warnings

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from common import (CPU_POWER_W, MODELS_DIR, RESULTS, count_nonzero_params, count_params, evaluate, file_kb,
                    load_data, load_model, macs, median_latency_ms, median_ms, set_seeds, weight_sparsity)

LATENCY_RUNS = {1: 100, 128: 20}  # batch 1: median of 100 runs, batch 128: median of 20 runs


def family(name):
    for prefix in ("baseline", "control", "global", "layerwise", "structured", "student"):
        if name.startswith(prefix):
            return prefix
    return "other"


def sparse_file_kb(model, name):
    """Store every weight tensor in CSR format (values float32, indices int32) and biases dense."""
    arrays = {}
    for pname, p in model.named_parameters():
        arr = p.detach().cpu().numpy().astype(np.float32)
        if pname.endswith("weight"):
            m = csr_matrix(arr.reshape(arr.shape[0], -1))
            arrays[pname + ".data"] = m.data.astype(np.float32)
            arrays[pname + ".indices"] = m.indices.astype(np.int32)
            arrays[pname + ".indptr"] = m.indptr.astype(np.int32)
        else:
            arrays[pname] = arr
    path = MODELS_DIR / f"{name}_sparse.npz"
    np.savez(path, **arrays)
    size = file_kb(path)
    path.unlink()
    return size


def model_order(name):
    order = {"baseline": 0, "control": 1, "global": 2, "layerwise": 3, "structured": 4, "student": 5}
    suffix = name.split("_")[-1]
    return (order.get(family(name), 9), 0 if not suffix.isdigit() else int(suffix), name)


def fc1_sparse_vs_dense(names):
    """Micro-benchmark of the biggest layer: dense F.linear vs a CSR sparse matrix product."""
    rows = []
    for name in names:
        if not name.startswith("global_"):
            continue
        model = load_model(name)
        W, b = model.fc1.weight.detach(), model.fc1.bias.detach()
        sparsity = (W == 0).float().mean().item()
        try:
            W_csr = W.to_sparse_csr()
        except Exception as exc:  # sparse support differs between builds
            rows.append({"model": name, "fc1_sparsity": round(sparsity, 4), "batch": "-", "dense_ms": "-",
                         "csr_ms": f"unsupported: {str(exc).splitlines()[0][:80]}", "csr_vs_dense": "-"})
            continue
        for batch, runs in LATENCY_RUNS.items():
            x = torch.randn(batch, W.shape[1])
            xt = x.t().contiguous()

            def dense():
                with torch.no_grad():
                    torch.nn.functional.linear(x, W, b)

            def sparse():
                with torch.no_grad():
                    torch.mm(W_csr, xt)

            d = median_ms(dense, runs)
            try:
                s = median_ms(sparse, runs)
                rows.append({"model": name, "fc1_sparsity": round(sparsity, 4), "batch": batch,
                             "dense_ms": round(d, 4), "csr_ms": round(s, 4), "csr_vs_dense": round(s / d, 2)})
            except Exception as exc:
                rows.append({"model": name, "fc1_sparsity": round(sparsity, 4), "batch": batch,
                             "dense_ms": round(d, 4), "csr_ms": f"failed: {str(exc).splitlines()[0][:80]}",
                             "csr_vs_dense": "-"})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    set_seeds()
    data = load_data()
    names = sorted([p.stem for p in MODELS_DIR.glob("*.pt")], key=model_order)
    print("models:", names)

    rows = []
    for name in names:
        model = load_model(name)
        dense_total, dense_effective = macs(model)
        lat1 = median_latency_ms(model, 1, LATENCY_RUNS[1])
        lat128 = median_latency_ms(model, 128, LATENCY_RUNS[128])
        row = {
            "model": name,
            "family": family(name),
            "params": count_params(model),
            "nonzero_params": count_nonzero_params(model),
            "weight_sparsity": round(weight_sparsity(model), 4),
            "test_accuracy": round(evaluate(model, data["X_test"], data["y_test"]), 4),
            "dense_size_kb": file_kb(MODELS_DIR / f"{name}.pt"),
            "sparse_csr_size_kb": sparse_file_kb(model, name),
            "latency_batch1_ms": round(lat1, 4),
            "latency_batch128_ms": round(lat128, 4),
            "macs_dense": dense_total,
            "macs_effective_nonzero": dense_effective,
            "energy_estimate_batch1_mJ": round(lat1 * CPU_POWER_W, 4),
        }
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "all_models.csv", index=False)

    micro = fc1_sparse_vs_dense(names)
    micro.to_csv(RESULTS / "fc1_sparse_vs_dense.csv", index=False)
    print(micro.to_string(index=False))
    print(f"threads used by PyTorch: {torch.get_num_threads()}, assumed CPU power for energy estimate: {CPU_POWER_W} W")


if __name__ == "__main__":
    main()
