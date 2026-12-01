"""Config-driven training script (Lab 6, items 1, 6 and 7).

Everything about a run comes from one YAML config plus optional --set overrides:
seed, data, model, optimizer, scheduler, accumulation, checkpointing and MLflow logging.

Examples (run from anywhere; paths are relative to the lab06 folder):
    python src/train.py --run-name baseline
    python src/train.py --run-name acc --set data.batch_size=64 --set train.accum_steps=4
    python src/train.py --run-name r1 --set train.epochs=8 --stop-after 3     # simulated interruption
    python src/train.py --run-name r1 --set train.epochs=8 --resume           # continue from last.pt
"""
import argparse
import json
import os
import time

import mlflow
import torch
import torch.nn as nn
import yaml

from common import (MemTracker, build_model, count_params, evaluate, flatten, load_config,
                    make_loaders, set_seed, train_one_epoch)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # lab06/: config.yaml, results/, checkpoints/ live here; the code lives in lab06/src/


def build_optimizer(model, cfg):
    o = cfg["optim"]
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    if o["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    raise ValueError(f"unknown optimizer: {o['name']}")


def build_scheduler(optimizer, cfg):
    s, S = cfg["sched"], torch.optim.lr_scheduler
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return S.StepLR(optimizer, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return S.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    if s["name"] == "plateau":
        return S.ReduceLROnPlateau(optimizer, mode="min", factor=s["factor"], patience=s["patience"])
    raise ValueError(f"unknown scheduler: {s['name']}")


def save_checkpoint(path, model, optimizer, scheduler, epochs_done, history, cfg, run_id):
    tmp = path + ".tmp"  # write-then-rename so a Ctrl+C during saving cannot corrupt last.pt
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epochs_done, "history": history, "cfg": cfg,
                "rng_cpu": torch.get_rng_state(), "mlflow_run_id": run_id}, tmp)
    os.replace(tmp, path)


def run(cfg, run_name, resume=False, stop_after=None):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if cfg["device"] in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = make_loaders(cfg)
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    mem = MemTracker(device)

    out_dir = os.path.join(cfg["output"]["dir"], run_name)
    ckpt_dir = os.path.join(cfg["checkpoint"]["dir"], run_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")

    start_epoch, history, run_id, best_acc = 0, [], None, 0.0
    if resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and ck["scheduler"] is not None:
            scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng_cpu"])
        start_epoch, history, run_id = ck["epoch"], ck["history"], ck["mlflow_run_id"]
        best_acc = max(h["val_acc"] for h in history)
        print(f"Resumed from {last_path} after epoch {start_epoch}")

    cfg_path = os.path.join(out_dir, "config_used.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name)
    status, interrupted = "FAILED", False
    try:
        if run_id is None:
            run_id = mlflow.active_run().info.run_id
            mlflow.log_params(flatten(cfg))
            mlflow.log_params({"model_params": count_params(model), "device": str(device),
                               "effective_batch": cfg["data"]["batch_size"] * cfg["train"]["accum_steps"]})
        else:
            mlflow.set_tag("resumed_from_epoch", start_epoch)

        epochs = cfg["train"]["epochs"]
        accum = cfg["train"]["accum_steps"]
        for epoch in range(start_epoch, epochs):
            # data order depends only on (seed, epoch), so a resumed run sees the same batches
            train_loader.generator.manual_seed(cfg["seed"] + epoch)
            tr = train_one_epoch(model, train_loader, criterion, optimizer, device, accum, mem)
            va = evaluate(model, val_loader, criterion, device)
            lr_used = optimizer.param_groups[0]["lr"]
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va["loss"])
            elif scheduler is not None:
                scheduler.step()

            rec = {"epoch": epoch + 1, "lr": lr_used, **tr, "val_loss": va["loss"], "val_acc": va["acc"]}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
            if va["acc"] > best_acc:
                best_acc = va["acc"]
                torch.save(model.state_dict(), best_path)
            save_checkpoint(last_path, model, optimizer, scheduler, epoch + 1, history, cfg, run_id)
            with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=1)
            print(f"[{run_name}] epoch {epoch + 1}/{epochs}  lr {lr_used:.5f}  "
                  f"train_loss {tr['train_loss']:.3f}  val_acc {va['acc']:.4f}  "
                  f"{tr['throughput']:.0f} samples/s  data_wait {100 * tr['data_wait_frac']:.0f}%", flush=True)

            if stop_after is not None and epoch + 1 >= stop_after:
                print(f"[{run_name}] simulated interruption after epoch {epoch + 1}", flush=True)
                interrupted = True
                break

        if not interrupted:
            model.load_state_dict(torch.load(best_path, map_location="cpu"))
            test = evaluate(model, test_loader, criterion, device)
            mlflow.log_metrics({"test_acc": test["acc"], "test_loss": test["loss"]})
            last = history[-1]
            summary = {
                "run_name": run_name, "epochs": epochs, "batch_size": cfg["data"]["batch_size"],
                "accum_steps": accum, "effective_batch": cfg["data"]["batch_size"] * accum,
                "steps_per_epoch": len(train_loader) // accum,
                "num_workers": cfg["data"]["num_workers"], "optimizer": cfg["optim"]["name"],
                "scheduler": cfg["sched"]["name"], "device": str(device),
                "final_train_loss": last["train_loss"], "final_val_acc": last["val_acc"],
                "best_val_acc": best_acc, "test_acc": test["acc"],
                "throughput_mean": sum(h["throughput"] for h in history) / len(history),
                "throughput_last_epoch": last["throughput"],
                "data_wait_frac_last_epoch": last["data_wait_frac"],
                "epoch_time_last_epoch": last["epoch_time"],
                "total_train_time_s": sum(h["epoch_time"] for h in history),
                "peak_mem_mb": last["peak_mem_mb"], "model_params": count_params(model),
                "model_size_mb": os.path.getsize(best_path) / 2**20,
            }
            summary_path = os.path.join(out_dir, "summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=1)
            for p in (cfg_path, os.path.join(out_dir, "history.json"), summary_path, best_path):
                mlflow.log_artifact(p)
            print(f"[{run_name}] done: final_val_acc {last['val_acc']:.4f}  test_acc {test['acc']:.4f}")
        status = "KILLED" if interrupted else "FINISHED"
    except KeyboardInterrupt:
        status = "KILLED"
        print(f"[{run_name}] Ctrl+C: last completed epoch is in {last_path}; rerun with --resume")
        raise
    finally:
        mlflow.end_run(status=status)


def main():
    os.chdir(ROOT)  # all relative paths in the config are relative to the lab06 folder
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true", help="continue run-name from checkpoints/<run-name>/last.pt")
    ap.add_argument("--stop-after", type=int, default=None, help="stop after N epochs (simulated interruption)")
    args = ap.parse_args()
    if args.resume and not args.run_name:
        ap.error("--resume needs --run-name")
    cfg = load_config(args.config, args.set)
    run(cfg, args.run_name or time.strftime("run_%Y%m%d_%H%M%S"), args.resume, args.stop_after)


if __name__ == "__main__":  # guard is required on Windows (DataLoader workers use spawn)
    main()
