"""Item 2: post-training dynamic quantization of the baseline model."""
import pandas as pd

from lab8_lib import RESULTS, load_data, load_model, make_dynamic, md_table, measure, pick_backend, set_seeds


def main():
    set_seeds()
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()
    base = load_model("baseline")
    rows = [measure("baseline_fp32", base, data), measure("baseline_dynamic_int8", make_dynamic(base), data)]
    df = pd.DataFrame(rows)
    df["backend"] = backend
    df.to_csv(RESULTS / "dynamic_quant.csv", index=False)
    print(md_table(df))


if __name__ == "__main__":
    main()
