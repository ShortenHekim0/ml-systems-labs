import pandas as pd
import torch

from common import (ALPHA, RESULTS, STUDENT_EPOCHS, TEMPERATURE, LR, count_params, evaluate, load_data,
                    load_model, predict_logits, save_model, set_seeds, student_cnn, train)

SEEDS = [42, 43, 44]


def main():
    set_seeds()
    data = load_data()
    teacher = load_model("baseline")
    teacher_acc = evaluate(teacher, data["X_test"], data["y_test"])
    teacher_logits = predict_logits(teacher, data["X_train"])  # fixed teacher outputs for the 55k train images
    print(f"teacher test accuracy {teacher_acc:.4f}, student parameters {count_params(student_cnn())}")

    rows, logs = [], []
    for seed in SEEDS:
        for kind in ("student_plain", "student_distilled"):
            set_seeds(seed)
            student = student_cnn()  # same initial weights for both kinds (same seed)
            use_teacher = kind == "student_distilled"
            logs += train(student, data, STUDENT_EPOCHS, LR, seed=seed,
                          teacher_logits=teacher_logits if use_teacher else None, name=f"{kind}_seed{seed}")
            rows.append({
                "model": kind, "seed": seed, "uses_teacher": use_teacher, "params": count_params(student),
                "val_accuracy": round(evaluate(student, data["X_val"], data["y_val"]), 4),
                "test_accuracy": round(evaluate(student, data["X_test"], data["y_test"]), 4),
            })
            print(rows[-1], flush=True)
            if seed == SEEDS[0]:
                save_model(kind, student)  # seed 42 models are used for the latency and size table

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "distillation_runs.csv", index=False)
    summary = df.groupby("model")["test_accuracy"].agg(["mean", "std", "min", "max"]).round(4).reset_index()
    summary.insert(1, "teacher_test_accuracy", round(teacher_acc, 4))
    summary.insert(2, "T", TEMPERATURE)
    summary.insert(3, "alpha", ALPHA)
    summary.to_csv(RESULTS / "distillation_summary.csv", index=False)
    pd.DataFrame(logs).to_csv(RESULTS / "student_training_logs.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
