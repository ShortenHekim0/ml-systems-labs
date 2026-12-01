# Lab 6: Training pipelines and project proposal

Layout: `config.yaml`, `README.md`, `proposal.*` and the outputs (`results/`, `checkpoints/`, `mlflow.db`) live in this folder, the code in `src/`.
The scripts can be started from anywhere; all paths are relative to this folder. The configuration lives in `config.yaml`; any value can be
overridden on the command line with `--set section.key=value`.

| File | Purpose | Lab item |
|---|---|---|
| `config.yaml` | single YAML config (seed, data, model, optimizer, scheduler, accumulation, checkpoints, MLflow) | 1 |
| `src/train.py` | config-driven training: seed, checkpoints, MLflow params/metrics/artifacts, `--resume`, `--stop-after` | 1, 6, 7 |
| `src/profile_epoch.py` | `torch.profiler` breakdown: data loading / forward / backward / optimizer step | 2 |
| `src/run_studies.py` | `workers`, `batch`, `sched`, `accum`, `resume` studies; writes tables and plots to `results/` | 3, 4, 5, 6, 7 |
| `src/common.py` | data, model, train/eval loops, memory probe | |
| `proposal.md` | one-page individual project proposal | 8 |

## Setup
```powershell
pip install -r requirements.txt
```
On a CPU-only Windows machine, install PyTorch with
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## Run
```powershell
python src/run_studies.py all --smoke      # 1. check the whole pipeline on tiny fake data first
python src/train.py --run-name baseline    # item 1: one logged 10-epoch run
python src/profile_epoch.py                # item 2
python src/run_studies.py all              # items 3-7 (finished runs are skipped on rerun)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Use `--subset 10000` with `src/run_studies.py` for quicker debugging runs (stored in `results_subset10000/`).

## Interrupt and resume (item 7)
```powershell
python src/train.py --run-name r1 --set train.epochs=8 --stop-after 3   # stops after epoch 3
python src/train.py --run-name r1 --set train.epochs=8 --resume         # continues from checkpoints/r1/last.pt
```
Pressing Ctrl+C during training also works: rerun with `--resume` to continue from the last finished epoch.
