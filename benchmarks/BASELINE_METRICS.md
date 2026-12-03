# CrossAbSense Baseline Metrics

## 1. GDPa1 Cross-Validation

CrossAbSense was trained using the default property-specific configurations and the original GDPa1 five-fold assignments. Checkpoints were selected based on validation Spearman correlation.

Results are reported as **mean ± standard deviation** across five validation folds.

| Property | Samples | Spearman ρ | Pearson r | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Tm2 | 193 | 0.445 ± 0.142 | 0.439 ± 0.203 | 2.896 ± 0.406 °C | −0.040 ± 0.316 |
| Titer | 239 | 0.397 ± 0.123 | 0.415 ± 0.138 | 118.058 ± 20.314 µg/mL | 0.037 ± 0.132 |

**Reproduction limitation:** Titer uses fallback values for descriptors that depend on ANARCI, BioPhi and ScaLoP. Tm2 is unaffected. These results represent an approximate reproduction rather than an exact replication of the paper.

## 2. AbEvolve Validation/Test Evaluation

The released CrossAbSense v0.9.1 checkpoints were evaluated on GDPa1 Tm2 and Titer measurements within AbEvolve's paired-chain splits.

| Split | Property | Samples | Spearman ρ | Pearson r | RMSE | R² |
|---|---|---:|---:|---:|---:|---:|
| Validation | Tm2 | 19 | 0.604 | 0.554 | 2.784 °C | 0.267 |
| Validation | Titer | 23 | 0.762 | 0.628 | 83.431 µg/mL | 0.289 |
| Test | Tm2 | 19 | 0.454 | 0.566 | 2.969 °C | 0.168 |
| Test | Titer | 29 | 0.533 | 0.516 | 120.790 µg/mL | 0.211 |

**These are diagnostic results, not independent held-out benchmarks.** All evaluated sequence pairs occur in GDPa1, the released models' training dataset. FLAb measurements and unsupported experimental endpoints were excluded.

## 3. AbEvolve Benchmarking

For fair comparison against other developability predictors:

- Train property-specific decoders using AbEvolve's shared cluster-aware partitions.
- Evaluate all architectures using identical splits and experimental endpoints.
- Report Spearman, Pearson, RMSE and R².
- Use GDPa3 as an independent external benchmark after checking for training-data overlap.

See [CrossAbSense inputs, outputs, and tensor shapes](CROSSABSENSE_IO.md) for model integration.