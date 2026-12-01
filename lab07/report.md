# Lab 7: Compression: pruning and distillation

## 1. Goal

TODO: 2-3 sentences in your own words. What did you compress (a 1M parameter CNN on Fashion-MNIST), with which methods (magnitude pruning, filter pruning, distillation) and what did you compare (accuracy, size, latency, compute, energy)?

## 2. Method

- Environment: Python 3.11.8, CPU only, PyTorch 2.3.1. Package versions: `results/versions.txt`. Seed 42 for everything.
- Data: Fashion-MNIST, normalised with mean 0.2860 and std 0.3530. 55k train, 5k validation (from the official train set), official 10k test set. Batch size 128.
- Baseline (teacher): CNN with three conv layers (32, 64, 128 filters), two pooling steps and two linear layers (144 and 10 units), about 1M parameters. Adam, learning rate 1e-3, 10 epochs.
- Unstructured magnitude pruning: weights of all conv and linear layers are ranked by absolute value and the smallest ones are masked, with sparsity targets 0.25, 0.5, 0.75, 0.9 and 0.95. Global pruning uses one threshold for the whole network, layer-wise pruning uses the same sparsity in each layer. Fine-tuning: 3 epochs, Adam, learning rate 5e-4, mask fixed (masked weights and their gradients stay zero). A control run fine-tunes the unpruned baseline for the same 3 epochs.
- Structured pruning: whole filters of every conv layer are removed by L2 norm (10%, 25% and 50% of the filters per layer). The next layer loses the matching input channels, so the result is a smaller dense model. Same 3 fine-tuning epochs.
- Latency: CPU, eval mode, no gradients, warm-up first, then the median of 100 runs for batch 1 and of 20 runs for batch 128.
- Size: dense `state_dict` file against a CSR sparse format (float32 values, int32 indices) written with scipy and numpy.
- Compute: multiply-accumulates (MACs) per image, counted from the layer shapes. For unstructured pruning the table also gives the MACs that remain if zero weights are skipped.
- Energy: only an estimate, latency times an assumed CPU power of 15 W (see `CPU_POWER_W` in `src/common.py`). It is proportional to latency, not a measurement.
- Distillation: student CNN (16, 32, 64 filters and 24 units, about 99k parameters), loss = alpha * CE + (1 - alpha) * T^2 * KL with T = 4 and alpha = 0.5. The KL term is computed as in the usual distillation recipe: `kl_div(log_softmax(student / T), softmax(teacher / T))`. Plain student and distilled student start from the same initial weights and use the same data order. Each pair is repeated with seeds 42, 43 and 44.

## 3. Results

## Pruning: accuracy against sparsity

| method | level | weight_sparsity | params | acc_before_finetune | acc_after_finetune |
|---|---|---|---|---|---|
| none (control) | 0 | 0.0 | 997434 | 0.9224 | 0.9276 |
| global | 0.25 | 0.25 | 997434 | 0.9221 | 0.9271 |
| global | 0.5 | 0.5 | 997434 | 0.9225 | 0.9285 |
| global | 0.75 | 0.75 | 997434 | 0.9198 | 0.932 |
| global | 0.9 | 0.9 | 997434 | 0.86 | 0.9277 |
| global | 0.95 | 0.95 | 997434 | 0.6267 | 0.9261 |
| layerwise | 0.25 | 0.25 | 997434 | 0.914 | 0.9289 |
| layerwise | 0.5 | 0.5 | 997434 | 0.8432 | 0.9301 |
| layerwise | 0.75 | 0.75 | 997434 | 0.4895 | 0.9198 |
| layerwise | 0.9 | 0.9 | 997434 | 0.152 | 0.8889 |
| layerwise | 0.95 | 0.95 | 997434 | 0.1565 | 0.8541 |
| structured | 10% filters | 0.109 | 888665 | 0.9177 | 0.9268 |
| structured | 25% filters | 0.2669 | 731194 | 0.8833 | 0.922 |
| structured | 50% filters | 0.5223 | 476474 | 0.7961 | 0.9212 |

## Sparsity per layer for global pruning

| target_sparsity | conv1.weight | conv2.weight | conv3.weight | fc1.weight | fc2.weight |
|---|---|---|---|---|---|
| 0.25 | 0.0035 | 0.0681 | 0.0851 | 0.2676 | 0.0625 |
| 0.5 | 0.0382 | 0.1688 | 0.2075 | 0.5313 | 0.1472 |
| 0.75 | 0.0868 | 0.434 | 0.5034 | 0.7773 | 0.3979 |
| 0.9 | 0.1458 | 0.6893 | 0.7538 | 0.9168 | 0.6826 |
| 0.95 | 0.2118 | 0.8045 | 0.8623 | 0.9606 | 0.7924 |

## Size and latency of every model

| model | family | params | nonzero_params | test_accuracy | dense_size_kb | sparse_csr_size_kb | latency_batch1_ms | latency_batch128_ms |
|---|---|---|---|---|---|---|---|---|
| baseline | baseline | 997434 | 997434 | 0.9224 | 3899.9 | 7797.6 | 0.7715 | 32.6553 |
| control_0 | control | 997434 | 997434 | 0.9276 | 3899.9 | 7797.6 | 0.8645 | 43.4348 |
| global_25 | global | 997434 | 748170 | 0.9271 | 3899.9 | 5850.3 | 0.8218 | 44.4539 |
| global_50 | global | 997434 | 498906 | 0.9285 | 3899.9 | 3902.9 | 0.8008 | 44.6346 |
| global_75 | global | 997434 | 249642 | 0.932 | 3899.9 | 1955.5 | 0.8259 | 44.4439 |
| global_90 | global | 997434 | 100084 | 0.9277 | 3899.9 | 787.1 | 0.8125 | 44.164 |
| global_95 | global | 997434 | 50231 | 0.9261 | 3899.9 | 397.6 | 0.8316 | 44.8422 |
| layerwise_25 | layerwise | 997434 | 748170 | 0.9289 | 3899.9 | 5850.3 | 0.8276 | 45.644 |
| layerwise_50 | layerwise | 997434 | 498906 | 0.9301 | 3899.9 | 3902.9 | 0.7648 | 45.4576 |
| layerwise_75 | layerwise | 997434 | 249642 | 0.9198 | 3899.9 | 1955.5 | 0.8167 | 43.9859 |
| layerwise_90 | layerwise | 997434 | 100084 | 0.8889 | 3899.9 | 787.1 | 0.984 | 42.8504 |
| layerwise_95 | layerwise | 997434 | 50230 | 0.8541 | 3899.9 | 397.6 | 0.8098 | 48.178 |
| structured_10 | structured | 888665 | 888665 | 0.9268 | 3474.9 | 6947.9 | 0.6813 | 46.0021 |
| structured_25 | structured | 731194 | 731194 | 0.922 | 2859.9 | 5717.6 | 0.622 | 36.5918 |
| structured_50 | structured | 476474 | 476474 | 0.9212 | 1864.9 | 3727.6 | 0.8484 | 30.2307 |
| student_distilled | student | 98834 | 98834 | 0.9088 | 389.8 | 777.3 | 0.5334 | 20.9466 |
| student_plain | student | 98834 | 98834 | 0.9068 | 389.8 | 777.3 | 0.7117 | 25.9763 |

## First fully connected layer: dense kernel against CSR sparse kernel

| model | fc1_sparsity | batch | dense_ms | csr_ms | csr_vs_dense |
|---|---|---|---|---|---|
| global_25 | 0.2676 | 1 | 0.0955 | 1.0284 | 10.77 |
| global_25 | 0.2676 | 128 | 2.1356 | 8.974 | 4.2 |
| global_50 | 0.5313 | 1 | 0.0785 | 0.7136 | 9.1 |
| global_50 | 0.5313 | 128 | 1.8643 | 6.0851 | 3.26 |
| global_75 | 0.7773 | 1 | 0.0821 | 0.4087 | 4.98 |
| global_75 | 0.7773 | 128 | 2.1998 | 2.7173 | 1.24 |
| global_90 | 0.9168 | 1 | 0.078 | 0.2684 | 3.44 |
| global_90 | 0.9168 | 128 | 2.1714 | 1.1171 | 0.51 |
| global_95 | 0.9606 | 1 | 0.0813 | 0.1641 | 2.02 |
| global_95 | 0.9606 | 128 | 1.8555 | 0.3212 | 0.17 |

## Distillation (3 seeds)

| model | teacher_test_accuracy | T | alpha | mean | std | min | max |
|---|---|---|---|---|---|---|---|
| student_distilled | 0.9224 | 4.0 | 0.5 | 0.9079 | 0.0013 | 0.9064 | 0.9088 |
| student_plain | 0.9224 | 4.0 | 0.5 | 0.9065 | 0.0027 | 0.9037 | 0.9091 |

## Efficiency pillars (Ch. 9)

| Model | Data | Model (params, non-zero, size dense / CSR KB) | Compute (MACs dense / non-zero, latency b1 / b128 ms) | Energy (estimate, mJ per image at 15.0 W) | Test accuracy |
|---|---|---|---|---|---|
| baseline | 55k labelled images, 10 epochs | 997434, 997434, 3899.9 / 7797.6 | 8355744 / 8355744, 0.7715 / 32.6553 | 11.5732 | 0.9224 |
| global_90 | same data, 3 extra fine-tuning epochs | 997434, 100084, 3899.9 / 787.1 | 8355744 / 2280337, 0.8125 / 44.164 | 12.1875 | 0.9277 |
| layerwise_90 | same data, 3 extra fine-tuning epochs | 997434, 100084, 3899.9 / 787.1 | 8355744 / 835702, 0.984 / 42.8504 | 14.76 | 0.8889 |
| structured_50 | same data, 3 extra fine-tuning epochs | 476474, 476474, 1864.9 / 3727.6 | 2372256 / 2372256, 0.8484 / 30.2307 | 12.726 | 0.9212 |
| student_plain | 55k labelled images, 10 epochs | 98834, 98834, 389.8 / 777.3 | 1994736 / 1994736, 0.7117 / 25.9763 | 10.6748 | 0.9068 |
| student_distilled | 55k images + teacher soft labels (T=4), 10 epochs | 98834, 98834, 389.8 / 777.3 | 1994736 / 1994736, 0.5334 / 20.9466 | 8.0017 | 0.9088 |

### 3.1 Baseline

TODO: accuracy, parameters, size and latency of the baseline (`results/all_models.csv`).

### 3.2 Sparsity curves

![Accuracy vs sparsity](results/accuracy_vs_sparsity.png)

TODO: table from `results/pruning_results.csv` and short description of the curves (global against layer-wise against structured, before and after fine-tuning). Look at `results/layer_sparsity.csv` to see which layers global pruning removes most.

### 3.3 Size and latency

TODO: table with dense size, CSR size, latency for batch 1 and 128 (`results/all_models.csv`) and the dense against CSR kernel table (`results/fc1_sparse_vs_dense.csv`).

TODO: explain in your own words why unstructured sparsity rarely speeds up dense CPU kernels, and when the CSR format is smaller than the dense file.

### 3.4 Distillation

TODO: table from `results/distillation_summary.csv` (mean and standard deviation over 3 seeds) and the per-seed values from `results/distillation_runs.csv`. Compare the distilled and the plain student, and put the baseline (teacher) next to them.

### 3.5 Efficiency pillars (Ch. 9)

TODO: table by data, model, compute and energy (see "Efficiency pillars" in `results/summary.md`).

## 4. Conclusions

1. TODO
2. TODO
3. TODO
