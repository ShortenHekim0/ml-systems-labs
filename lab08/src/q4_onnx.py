"""Item 4: export the FP32 baseline to ONNX, check numerical agreement and measure ONNX Runtime latency."""
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from lab8_lib import ONNX_DIR, RESULTS, load_data, load_model, median_latency_ms, set_seeds
from common import median_ms

TOLERANCE = 1e-4


def main():
    set_seeds()
    data = load_data()
    model = load_model("baseline").eval()
    path = ONNX_DIR / "baseline.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)  # classic exporter
    except TypeError:  # older PyTorch without the dynamo argument
        torch.onnx.export(model, dummy, str(path), **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))
    print("ONNX file written and checked:", path)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = data["X_test"][:1000]
    with torch.no_grad():
        torch_out = model(x).numpy()
    onnx_out = sess.run(None, {"input": x.numpy()})[0]
    max_diff = float(np.abs(torch_out - onnx_out).max())
    agree = max_diff < TOLERANCE
    pred_match = float((torch_out.argmax(1) == onnx_out.argmax(1)).mean())
    print(f"max abs difference: {max_diff:.3e} (tolerance {TOLERANCE:.0e}) -> {'OK' if agree else 'FAIL'}")
    print(f"prediction agreement: {pred_match:.4f}")

    rows = []
    for batch, runs in ((1, 100), (128, 20)):
        xb = torch.randn(batch, 1, 28, 28)
        xn = xb.numpy()
        t_ms = median_latency_ms(model, batch, runs)
        o_ms = median_ms(lambda: sess.run(None, {"input": xn}), runs)
        rows.append({"batch": batch, "pytorch_ms": round(t_ms, 4), "onnxruntime_ms": round(o_ms, 4)})
    df = pd.DataFrame(rows)
    df["max_abs_diff"] = max_diff
    df["within_1e-4"] = agree
    df["prediction_agreement"] = pred_match
    df.to_csv(RESULTS / "onnx_validation.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
