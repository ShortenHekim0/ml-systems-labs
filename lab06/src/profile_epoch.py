"""Profile one training epoch with torch.profiler (Lab 6, item 2).

Reports the share of time spent on data loading, forward, backward and the optimizer step.
The first batch (worker start-up + first forward/backward) is run as warm-up and not profiled.

    python src/profile_epoch.py                    # full epoch with the settings in config.yaml
    python src/profile_epoch.py --set data.num_workers=0
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from common import build_model, load_config, make_loaders, set_seed
from train import build_optimizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # lab06/: config.yaml, results/, checkpoints/ live here; the code lives in lab06/src/
PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--max-steps", type=int, default=None, help="profile only N steps (debugging)")
    ap.add_argument("--out", default=os.path.join("results", "profile"))
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)

    set_seed(cfg["seed"])
    cuda = cfg["device"] in ("auto", "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    train_loader, _, _ = make_loaders(cfg)
    model = build_model(cfg).to(device).train()
    optimizer, criterion = build_optimizer(model, cfg), nn.CrossEntropyLoss()

    def sync():
        if cuda:
            torch.cuda.synchronize()

    it = iter(train_loader)
    x, y = next(it)  # warm-up batch
    loss = criterion(model(x.to(device)), y.to(device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    sync()

    n = args.max_steps or (len(train_loader) - 1)
    wall = dict.fromkeys(PHASES, 0.0)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=acts) as prof:
        for _ in range(n):
            t = time.perf_counter()
            with record_function("data_loading"):
                x, y = next(it)
                x, y = x.to(device), y.to(device)
            sync(); wall["data_loading"] += time.perf_counter() - t

            t = time.perf_counter()
            with record_function("forward"):
                loss = criterion(model(x), y)
            sync(); wall["forward"] += time.perf_counter() - t

            t = time.perf_counter()
            with record_function("backward"):
                loss.backward()
            sync(); wall["backward"] += time.perf_counter() - t

            t = time.perf_counter()
            with record_function("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            sync(); wall["optimizer_step"] += time.perf_counter() - t

    events = {e.key: e for e in prof.key_averages()}
    prof_s = {p: events[p].cpu_time_total / 1e6 for p in PHASES}  # microseconds -> seconds
    p_tot, w_tot = sum(prof_s.values()), sum(wall.values())
    rows = [[p, prof_s[p], 100 * prof_s[p] / p_tot, wall[p], 100 * wall[p] / w_tot] for p in PHASES]

    lines = ["| Phase | profiler time (s) | profiler share | wall-clock (s) | wall-clock share |",
             "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]:.1f} | {r[2]:.1f}% | {r[3]:.1f} | {r[4]:.1f}% |" for r in rows]
    table = "\n".join(lines)
    header = (f"Profiled {n} steps, batch {cfg['data']['batch_size']}, "
              f"num_workers {cfg['data']['num_workers']}, device {device}\n\n")
    with open(os.path.join(args.out, "breakdown.md"), "w", encoding="utf-8") as f:
        f.write(header + table + "\n")
    with open(os.path.join(args.out, "breakdown.json"), "w", encoding="utf-8") as f:
        json.dump({"steps": n, "profiler_s": prof_s, "wall_s": wall}, f, indent=1)
    sort_key = "self_cuda_time_total" if cuda else "self_cpu_time_total"
    with open(os.path.join(args.out, "top_ops.txt"), "w", encoding="utf-8") as f:
        f.write(prof.key_averages().table(sort_by=sort_key, row_limit=20))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(PHASES, [r[2] for r in rows])
    ax.set_ylabel("share of epoch time (%)")
    ax.set_title(f"Epoch time breakdown (num_workers={cfg['data']['num_workers']})")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "breakdown.png"), dpi=150)
    print(header + table)


if __name__ == "__main__":
    main()
