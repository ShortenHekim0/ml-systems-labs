"""Item 3: post-training static quantization, calibrated on 500 random training images."""
import pandas as pd

from lab8_lib import (RESULTS, calibration_batch, load_data, load_model, make_static, md_table, measure,
                      pick_backend, set_seeds)


def main():
    set_seeds()
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()
    base = load_model("baseline")
    calib = calibration_batch(data)
    print("calibration images:", calib.shape[0])
    static = make_static(base, calib, backend)
    rows = [measure("baseline_fp32", base, data), measure("baseline_static_int8", static, data)]
    df = pd.DataFrame(rows)
    df["backend"] = backend
    df["calibration_images"] = calib.shape[0]
    df.to_csv(RESULTS / "static_quant.csv", index=False)
    print(md_table(df))


if __name__ == "__main__":
    main()
