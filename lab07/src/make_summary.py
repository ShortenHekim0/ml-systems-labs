import pandas as pd

from common import CPU_POWER_W, RESULTS, md_table

PILLAR_MODELS = ["baseline", "global_90", "layerwise_90", "structured_50", "student_plain", "student_distilled"]
DATA_NOTES = {
    "baseline": "55k labelled images, 10 epochs",
    "global_90": "same data, 3 extra fine-tuning epochs",
    "layerwise_90": "same data, 3 extra fine-tuning epochs",
    "structured_50": "same data, 3 extra fine-tuning epochs",
    "student_plain": "55k labelled images, 10 epochs",
    "student_distilled": "55k images + teacher soft labels (T=4), 10 epochs",
}


def main():
    all_models = pd.read_csv(RESULTS / "all_models.csv").set_index("model")
    parts = ["# Lab 7 summary\n"]

    pruning = pd.read_csv(RESULTS / "pruning_results.csv")
    parts.append("## Pruning: accuracy against sparsity\n\n" + md_table(pruning))

    layer = pd.read_csv(RESULTS / "layer_sparsity.csv")
    layer = layer[layer["method"] == "global"].pivot(index="target_sparsity", columns="layer", values="layer_sparsity")
    parts.append("## Sparsity per layer for global pruning\n\n" + md_table(layer.reset_index()))

    cols = ["family", "params", "nonzero_params", "test_accuracy", "dense_size_kb", "sparse_csr_size_kb",
            "latency_batch1_ms", "latency_batch128_ms"]
    parts.append("## Size and latency of every model\n\n" + md_table(all_models[cols].reset_index()))

    micro = pd.read_csv(RESULTS / "fc1_sparse_vs_dense.csv")
    parts.append("## First fully connected layer: dense kernel against CSR sparse kernel\n\n" + md_table(micro))

    dist = pd.read_csv(RESULTS / "distillation_summary.csv")
    parts.append("## Distillation (3 seeds)\n\n" + md_table(dist))

    rows = []
    for name in PILLAR_MODELS:
        if name not in all_models.index:
            continue
        m = all_models.loc[name]
        rows.append({
            "Model": name,
            "Data": DATA_NOTES[name],
            "Model (params, non-zero, size dense / CSR KB)":
                f"{m['params']}, {m['nonzero_params']}, {m['dense_size_kb']} / {m['sparse_csr_size_kb']}",
            "Compute (MACs dense / non-zero, latency b1 / b128 ms)":
                f"{m['macs_dense']} / {m['macs_effective_nonzero']}, {m['latency_batch1_ms']} / {m['latency_batch128_ms']}",
            f"Energy (estimate, mJ per image at {CPU_POWER_W} W)": m["energy_estimate_batch1_mJ"],
            "Test accuracy": m["test_accuracy"],
        })
    parts.append("## Efficiency pillars (Ch. 9)\n\n" + md_table(pd.DataFrame(rows)))
    (RESULTS / "summary.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("written results/summary.md")


if __name__ == "__main__":
    main()
