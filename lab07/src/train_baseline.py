import pandas as pd

from common import (BASELINE_EPOCHS, FT_LR, LR, RESULTS, baseline_cnn, count_params, evaluate,
                    load_data, save_model, set_seeds, train)


def main():
    set_seeds()
    data = load_data()
    model = baseline_cnn()
    print("baseline parameters:", count_params(model))
    log = train(model, data, BASELINE_EPOCHS, LR, name="baseline")
    test_acc = evaluate(model, data["X_test"], data["y_test"])
    val_acc = evaluate(model, data["X_val"], data["y_val"])
    print(f"baseline test accuracy {test_acc:.4f}")
    save_model("baseline", model)
    pd.DataFrame(log).to_csv(RESULTS / "baseline_training_log.csv", index=False)
    pd.DataFrame([{
        "model": "baseline", "params": count_params(model), "epochs": BASELINE_EPOCHS,
        "val_accuracy": round(val_acc, 4), "test_accuracy": round(test_acc, 4),
    }]).to_csv(RESULTS / "baseline_metrics.csv", index=False)


if __name__ == "__main__":
    main()
