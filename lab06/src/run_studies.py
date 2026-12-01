"""Runs the Lab 6 studies (items 3-7) as separate processes, then writes tables and plots.

    python src/run_studies.py all --smoke      # fast end-to-end check on fake data
    python src/run_studies.py workers          # item 3
    python src/run_studies.py batch            # item 4
    python src/run_studies.py sched            # item 5
    python src/run_studies.py accum            # item 6
    python src/run_studies.py resume           # item 7
    python src/run_studies.py all              # everything (finished runs are skipped; --force reruns)

Every run is its own `python train.py ...` process, so memory numbers are not polluted by earlier runs.
Tables (markdown, ready to paste into report.md) and PNG plots land in results/.
"""
import argparse
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # lab06/: config.yaml, results/, checkpoints/ live here; the code lives in lab06/src/
STATE = {"res": "results", "ckpt": "checkpoints", "common": [], "smoke": False}


def E(n):
    """Epoch budget; capped at 2 in smoke mode."""
    return min(n, 2) if STATE["smoke"] else n


# ------------------------------------------------------------------ helpers
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summary(name):
    return load_json(os.path.join(STATE["res"], name, "summary.json"))


def history(name):
    return load_json(os.path.join(STATE["res"], name, "history.json"))


def train(name, sets, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--run-name", name]
    for s in STATE["common"] + list(sets):
        cmd += ["--set", s]
    cmd += list(extra)
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ensure(name, sets, force):
    if force or not os.path.exists(os.path.join(STATE["res"], name, "summary.json")):
        train(name, sets)
    return summary(name)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def save_text(fname, text):
    os.makedirs(STATE["res"], exist_ok=True)
    with open(os.path.join(STATE["res"], fname), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n{fname}:\n{text}\n")


def save_fig(fig, fname):
    fig.tight_layout()
    fig.savefig(os.path.join(STATE["res"], fname), dpi=150)
    plt.close(fig)


# ------------------------------------------------------- item 3: num_workers
def study_workers(force):
    ws = [0, 1, 2, 4, 8]
    rows, tput, wait = [], [], []
    for w in ws:
        s = ensure(f"workers_{w}", [f"data.num_workers={w}", "data.batch_size=128",
                                    f"train.epochs={E(2)}"], force)
        tput.append(s["throughput_last_epoch"])
        wait.append(100 * s["data_wait_frac_last_epoch"])
        rows.append([w, f"{tput[-1]:.0f}", f"{wait[-1]:.1f}", f"{s['epoch_time_last_epoch']:.1f}"])
    save_text("table_workers.md", md_table(
        ["num_workers", "throughput (samples/s)", "time waiting for data (% of epoch)", "epoch time (s)"], rows))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ws, tput, marker="o")
    ax[0].set(xlabel="num_workers", ylabel="throughput (samples/s)", title="Throughput vs workers")
    ax[1].bar([str(w) for w in ws], wait)
    ax[1].set(xlabel="num_workers", ylabel="% of epoch waiting for data", title="Data-loading wait")
    save_fig(fig, "workers.png")
    print(f"Highest throughput at num_workers={ws[tput.index(max(tput))]}")


# ----------------------------------------------------------- item 4: batch size
def study_batch(force):
    sizes = [32, 64, 128, 256, 512]
    rows, tput, mem, acc = [], [], [], []
    for b in sizes:
        s = ensure(f"batch_{b}", [f"data.batch_size={b}", f"train.epochs={E(5)}"], force)
        tput.append(s["throughput_mean"]); mem.append(s["peak_mem_mb"]); acc.append(100 * s["final_val_acc"])
        rows.append([b, s["steps_per_epoch"], f"{tput[-1]:.0f}", f"{mem[-1]:.0f}", f"{acc[-1]:.2f}",
                     f"{100 * s['test_acc']:.2f}"])
    save_text("table_batch.md", md_table(
        ["batch size", "steps/epoch", "throughput (samples/s)", "peak memory (MB)",
         "final val acc (%)", "test acc (%)"], rows))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, y, lab in zip(ax, [tput, mem, acc], ["throughput (samples/s)", "peak memory (MB)", "final val acc (%)"]):
        a.plot(sizes, y, marker="o")
        a.set(xscale="log", xlabel="batch size", ylabel=lab, xticks=sizes, xticklabels=sizes)
    save_fig(fig, "batch.png")


# ------------------------------------------------ item 5: schedulers / optimizers
def study_sched(force):
    sgd = ["optim.name=sgd", "optim.lr=0.05", "optim.weight_decay=0.0005"]
    adam = ["optim.name=adam", "optim.lr=0.001", "optim.weight_decay=0.0"]
    runs = [("sgd_step", sgd + ["sched.name=step"]), ("sgd_cosine", sgd + ["sched.name=cosine"]),
            ("sgd_plateau", sgd + ["sched.name=plateau"]), ("adam_cosine", adam + ["sched.name=cosine"])]
    rows, hist = [], {}
    for name, sets in runs:
        s = ensure(name, sets + [f"train.epochs={E(10)}"], force)
        hist[name] = history(name)
        rows.append([name, s["optimizer"], s["scheduler"], f"{s['final_train_loss']:.3f}",
                     f"{100 * s['final_val_acc']:.2f}", f"{100 * s['best_val_acc']:.2f}",
                     f"{100 * s['test_acc']:.2f}", f"{s['total_train_time_s']:.0f}"])
    save_text("table_sched.md", md_table(
        ["run", "optimizer", "scheduler", "final train loss", "final val acc (%)", "best val acc (%)",
         "test acc (%)", "train time (s)"], rows))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in hist.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [100 * r["val_acc"] for r in h], marker="o", label=name)
        ax[1].plot(ep, [r["lr"] for r in h], marker="o", label=name)
    ax[0].set(xlabel="epoch", ylabel="val acc (%)", title="Validation accuracy")
    ax[1].set(xlabel="epoch", ylabel="learning rate", yscale="log", title="Learning rate used in each epoch")
    ax[0].legend()
    save_fig(fig, "sched.png")


# ------------------------------------------------- item 6: gradient accumulation
def study_accum(force):
    runs = [("accum_bs256", ["data.batch_size=256", "train.accum_steps=1"]),
            ("accum_bs64x4", ["data.batch_size=64", "train.accum_steps=4"]),
            ("plain_bs64", ["data.batch_size=64", "train.accum_steps=1"])]
    rows, hist = [], {}
    for name, sets in runs:
        s = ensure(name, sets + [f"train.epochs={E(5)}"], force)
        hist[name] = history(name)
        rows.append([name, s["batch_size"], s["accum_steps"], s["effective_batch"], s["steps_per_epoch"],
                     f"{s['final_train_loss']:.3f}", f"{100 * s['final_val_acc']:.2f}",
                     f"{s['throughput_mean']:.0f}"])
    save_text("table_accum.md", md_table(
        ["run", "micro-batch", "accum steps", "effective batch", "optimizer steps/epoch",
         "final train loss", "final val acc (%)", "throughput (samples/s)"], rows))
    a, b = hist["accum_bs256"], hist["accum_bs64x4"]
    diff = max(abs(x["val_acc"] - y["val_acc"]) for x, y in zip(a, b)) * 100
    print(f"Max |val acc difference| between batch 256 and 64x4: {diff:.2f} percentage points")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in hist.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["train_loss"] for r in h], marker="o", label=name)
        ax[1].plot(ep, [100 * r["val_acc"] for r in h], marker="o", label=name)
    ax[0].set(xlabel="epoch", ylabel="train loss", title="Training loss")
    ax[1].set(xlabel="epoch", ylabel="val acc (%)", title="Validation accuracy")
    ax[0].legend()
    save_fig(fig, "accum.png")


# ------------------------------------------------------- item 7: resume
def study_resume(force):
    total, stop = E(8), (1 if STATE["smoke"] else 3)
    epochs = [f"train.epochs={total}"]
    ref = ensure("resume_reference", epochs, force)  # uninterrupted run, same seed
    name = "resume_interrupted"
    if force or not os.path.exists(os.path.join(STATE["res"], name, "summary.json")):
        train(name, epochs, ["--stop-after", str(stop)])  # process 1: dies after `stop` epochs
        train(name, epochs, ["--resume"])                 # process 2: continues from last.pt
    h_ref, h_res = history("resume_reference"), history(name)
    rows = [[a["epoch"], f"{100 * a['val_acc']:.2f}", f"{100 * b['val_acc']:.2f}",
             f"{abs(a['val_acc'] - b['val_acc']) * 100:.2f}", f"{a['train_loss']:.3f}", f"{b['train_loss']:.3f}"]
            for a, b in zip(h_ref, h_res)]
    save_text("table_resume.md", md_table(
        ["epoch", "reference val acc (%)", "resumed val acc (%)", "abs diff (pp)",
         "reference train loss", "resumed train loss"], rows))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key, lab in zip(ax, ["train_loss", "val_acc"], ["train loss", "val acc"]):
        a.plot([r["epoch"] for r in h_ref], [r[key] for r in h_ref], marker="o", label="uninterrupted")
        a.plot([r["epoch"] for r in h_res], [r[key] for r in h_res], marker="x", linestyle="--", label="interrupted + resumed")
        a.axvline(stop, color="gray", linestyle=":", label=f"interrupted after epoch {stop}")
        a.set(xlabel="epoch", ylabel=lab)
    ax[0].legend()
    save_fig(fig, "resume.png")


STUDIES = {"workers": study_workers, "batch": study_batch, "sched": study_sched,
           "accum": study_accum, "resume": study_resume}


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=list(STUDIES) + ["all"])
    ap.add_argument("--smoke", action="store_true", help="tiny fake-data run to test the whole pipeline")
    ap.add_argument("--subset", type=int, default=None, help="use only N training images (debugging)")
    ap.add_argument("--force", action="store_true", help="rerun even if results exist")
    args = ap.parse_args()

    def mode(tag, extra):
        STATE.update(res=f"results_{tag}", ckpt=f"checkpoints_{tag}", common=[
            f"output.dir=results_{tag}", f"checkpoint.dir=checkpoints_{tag}",
            f"mlflow.experiment=lab06_{tag}"] + extra)

    if args.smoke:
        STATE["smoke"] = True
        mode("smoke", ["data.dataset=fake", "data.val_size=200", "model.width=16"])
    elif args.subset:
        mode(f"subset{args.subset}", [f"data.subset={args.subset}"])
        print("Subset runs are for debugging; say so in the report if you use them for the final numbers.")

    for name in (STUDIES if args.study == "all" else [args.study]):
        print(f"\n===== study: {name} =====")
        STUDIES[name](args.force)


if __name__ == "__main__":
    main()
