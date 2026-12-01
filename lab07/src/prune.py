import copy

import matplotlib
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FINETUNE_EPOCHS, FT_LR, RESULTS, CNN, count_params, evaluate, load_data, load_model,
                    prunable_weights, save_model, set_seeds, train, weight_sparsity)

SPARSITIES = [0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_RATIOS = [0.10, 0.25, 0.50]


# ---------------------------------------------------------------- unstructured magnitude pruning
def make_masks(model, sparsity, method):
    """Rank weights by absolute value and mask the smallest ones.
    global: one threshold for all layers together. layerwise: the same sparsity in every layer."""
    weights = dict(prunable_weights(model))
    masks = {}
    if method == "global":
        all_abs = torch.cat([w.detach().abs().flatten() for w in weights.values()])
        k = int(round(sparsity * all_abs.numel()))
        threshold = torch.kthvalue(all_abs, k).values if k > 0 else None
        for name, w in weights.items():
            masks[name] = (w.detach().abs() > threshold).float() if threshold is not None else torch.ones_like(w)
    else:
        for name, w in weights.items():
            k = int(round(sparsity * w.numel()))
            if k > 0:
                threshold = torch.kthvalue(w.detach().abs().flatten(), k).values
                masks[name] = (w.detach().abs() > threshold).float()
            else:
                masks[name] = torch.ones_like(w)
    return masks


def apply_masks(model, masks):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, mask in masks.items():
            params[name].mul_(mask)


# ---------------------------------------------------------------- structured pruning
def prune_filters(model, ratio):
    """Remove whole filters (output channels) of every conv layer, ranked by L2 norm of the filter.
    The next layer loses the matching input channels, so the result is a really smaller dense model."""
    convs = [model.conv1, model.conv2, model.conv3]
    keeps = []
    for conv in convs:
        out = conv.out_channels
        n_keep = max(1, out - int(round(ratio * out)))
        norms = conv.weight.detach().flatten(1).norm(p=2, dim=1)
        keeps.append(torch.argsort(norms, descending=True)[:n_keep].sort().values)
    fc = model.fc1.out_features
    new = CNN(len(keeps[0]), len(keeps[1]), len(keeps[2]), fc)
    c3_old = model.conv3.out_channels
    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[keeps[0]])
        new.conv1.bias.copy_(model.conv1.bias[keeps[0]])
        new.conv2.weight.copy_(model.conv2.weight[keeps[1]][:, keeps[0]])
        new.conv2.bias.copy_(model.conv2.bias[keeps[1]])
        new.conv3.weight.copy_(model.conv3.weight[keeps[2]][:, keeps[1]])
        new.conv3.bias.copy_(model.conv3.bias[keeps[2]])
        fc1_w = model.fc1.weight.view(fc, c3_old, 7, 7)[:, keeps[2]].reshape(fc, -1)
        new.fc1.weight.copy_(fc1_w)
        new.fc1.bias.copy_(model.fc1.bias)
        new.fc2.weight.copy_(model.fc2.weight)
        new.fc2.bias.copy_(model.fc2.bias)
    return new


def main():
    set_seeds()
    data = load_data()
    base = load_model("baseline")
    base_params = count_params(base)
    base_acc = evaluate(base, data["X_test"], data["y_test"])
    print(f"baseline test accuracy {base_acc:.4f}, parameters {base_params}")

    rows, layer_rows, logs = [], [], []

    # control: fine-tune the unpruned baseline for the same 3 epochs (sparsity 0)
    model = copy.deepcopy(base)
    masks = make_masks(model, 0.0, "global")
    logs += train(model, data, FINETUNE_EPOCHS, FT_LR, masks=masks, name="control_0")
    acc = evaluate(model, data["X_test"], data["y_test"])
    save_model("control_0", model)
    rows.append({"method": "none (control)", "level": "0", "weight_sparsity": 0.0, "params": count_params(model),
                 "acc_before_finetune": round(base_acc, 4), "acc_after_finetune": round(acc, 4)})

    for method in ("global", "layerwise"):
        for s in SPARSITIES:
            name = f"{method}_{int(s * 100)}"
            model = copy.deepcopy(base)
            masks = make_masks(model, s, method)
            apply_masks(model, masks)
            acc_before = evaluate(model, data["X_test"], data["y_test"])
            logs += train(model, data, FINETUNE_EPOCHS, FT_LR, masks=masks, name=name)
            acc_after = evaluate(model, data["X_test"], data["y_test"])
            save_model(name, model)
            rows.append({"method": method, "level": str(s), "weight_sparsity": round(weight_sparsity(model), 4),
                         "params": count_params(model), "acc_before_finetune": round(acc_before, 4),
                         "acc_after_finetune": round(acc_after, 4)})
            for lname, w in prunable_weights(model):
                layer_rows.append({"method": method, "target_sparsity": s, "layer": lname,
                                   "layer_sparsity": round((w == 0).float().mean().item(), 4)})
            print(f"{name}: sparsity {rows[-1]['weight_sparsity']} before {acc_before:.4f} after {acc_after:.4f}", flush=True)

    for ratio in FILTER_RATIOS:
        name = f"structured_{int(ratio * 100)}"
        model = prune_filters(base, ratio)
        acc_before = evaluate(model, data["X_test"], data["y_test"])
        logs += train(model, data, FINETUNE_EPOCHS, FT_LR, name=name)
        acc_after = evaluate(model, data["X_test"], data["y_test"])
        save_model(name, model)
        removed = 1.0 - count_params(model) / base_params
        rows.append({"method": "structured", "level": f"{int(ratio * 100)}% filters", "weight_sparsity": round(removed, 4),
                     "params": count_params(model), "acc_before_finetune": round(acc_before, 4),
                     "acc_after_finetune": round(acc_after, 4)})
        print(f"{name}: widths {model.widths()} removed {removed:.3f} before {acc_before:.4f} after {acc_after:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "pruning_results.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(RESULTS / "layer_sparsity.csv", index=False)
    pd.DataFrame(logs).to_csv(RESULTS / "finetune_logs.csv", index=False)
    plot(df)


def plot(df):
    control = df[df["method"] == "none (control)"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {"global": ("tab:blue", "o"), "layerwise": ("tab:orange", "s"), "structured": ("tab:green", "^")}
    for method, (color, marker) in styles.items():
        sub = df[df["method"] == method]
        xs = [0.0] + sub["weight_sparsity"].tolist() if method != "structured" else [0.0] + sub["weight_sparsity"].tolist()
        after = [control["acc_after_finetune"]] + sub["acc_after_finetune"].tolist()
        before = [control["acc_before_finetune"]] + sub["acc_before_finetune"].tolist()
        label = {"global": "unstructured, global", "layerwise": "unstructured, layer-wise",
                 "structured": "structured (filters)"}[method]
        ax.plot(xs, after, marker=marker, color=color, label=f"{label}, after fine-tuning")
        ax.plot(xs, before, marker=marker, color=color, linestyle="--", alpha=0.5, label=f"{label}, before fine-tuning")
    ax.set_xlabel("Fraction of parameters zeroed (unstructured) or removed (structured)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs sparsity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_vs_sparsity.png", dpi=150)


if __name__ == "__main__":
    main()
