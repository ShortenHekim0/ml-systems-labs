"""Item 5: compare baseline, pruned, distilled and all quantized combinations in one table and two plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from lab8_lib import (RESULTS, calibration_batch, load_data, load_model, make_dynamic, make_static, md_table,
                      measure, pick_backend, set_seeds)

PRUNED = "global_90"          # change this name if you prefer another pruned model from Lab 7
DISTILLED = "student_distilled"


def main():
    set_seeds()
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()
    calib = calibration_batch(data)
    base, pruned, student = load_model("baseline"), load_model(PRUNED), load_model(DISTILLED)

    variants = [
        ("baseline", base),
        ("pruned", pruned),
        ("distilled", student),
        ("dynamic_quant", make_dynamic(base)),
        ("static_quant", make_static(base, calib, backend)),
        ("pruned+dynamic", make_dynamic(pruned)),
        ("pruned+static", make_static(pruned, calib, backend)),
        ("distilled+dynamic", make_dynamic(student)),
        ("distilled+static", make_static(student, calib, backend)),
    ]
    rows = []
    for name, model in variants:
        rows.append(measure(name, model, data))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["backend"] = backend
    df.to_csv(RESULTS / "variant_comparison.csv", index=False)
    print(md_table(df))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, xcol, xlabel in ((axes[0], "latency_batch1_ms", "Latency, batch 1 (ms)"),
                             (axes[1], "size_kb", "Model size (KB)")):
        ax.scatter(df[xcol], df["test_accuracy"])
        for _, r in df.iterrows():
            ax.annotate(r["variant"], (r[xcol], r["test_accuracy"]), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy")
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Accuracy vs latency")
    axes[1].set_title("Accuracy vs size")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants_accuracy_latency_size.png", dpi=150)


if __name__ == "__main__":
    main()
