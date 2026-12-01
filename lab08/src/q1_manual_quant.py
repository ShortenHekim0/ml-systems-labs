"""Item 1: quantize weight tensors by hand (symmetric, zero-point 0) at 8, 4 and 2 bits."""
import pandas as pd
import torch

from lab8_lib import RESULTS, load_model, md_table, set_seeds


def quantize_symmetric(w, bits, per_channel):
    """Return (dequantized tensor, integer tensor). Scale = max(abs(W)) / qmax, zero-point = 0."""
    qmax = 2 ** (bits - 1) - 1  # 127, 7, 1
    w2d = w.reshape(w.shape[0], -1)
    max_abs = w2d.abs().amax(dim=1, keepdim=True) if per_channel else w2d.abs().max()
    scale = (max_abs / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(w2d / scale), -qmax - 1, qmax)
    return (q * scale).reshape(w.shape), q.reshape(w.shape)


def main():
    set_seeds()
    model = load_model("baseline")
    tensors = {"fc1.weight": model.fc1.weight.detach(), "conv3.weight": model.conv3.weight.detach()}
    rows = []
    for tname, w in tensors.items():
        for bits in (8, 4, 2):
            for per_channel in (False, True):
                w_hat, q = quantize_symmetric(w, bits, per_channel)
                err = w - w_hat
                rows.append({
                    "tensor": tname, "shape": tuple(w.shape), "bits": bits,
                    "scaling": "per-channel" if per_channel else "per-tensor",
                    "mse": float(torch.mean(err ** 2)), "max_abs_error": float(err.abs().max()),
                    "distinct_levels_used": int(torch.unique(q).numel()),
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "manual_quantization.csv", index=False)
    print(md_table(df.assign(mse=df["mse"].map("{:.3e}".format), max_abs_error=df["max_abs_error"].map("{:.3e}".format))))


if __name__ == "__main__":
    main()
