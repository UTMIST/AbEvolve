# CrossAbSense baseline metrics

## GDPa1 cross-validation

Full five-fold CV on Modal using upstream GDPa1 fold assignments and default
property settings. Each fold selects its checkpoint by validation Spearman.
Values are **mean ± population standard deviation** across validation folds.

| Property | Labelled rows | Spearman | Pearson r | RMSE | R² |
| --- | --- | --- | --- | --- | --- |
| Thermostability (Tm2) | 193 | 0.445 ± 0.142 | 0.439 ± 0.203 | 2.896 ± 0.406 °C | −0.040 ± 0.316 |
| Expression (Titer) | 239 | 0.397 ± 0.123 | 0.415 ± 0.138 | 118.058 ± 20.314 µg/mL | 0.037 ± 0.132 |

Both runs saved five fold checkpoints and a final model trained on all labelled
rows. Artifacts are on Modal Volume `crossabsense-data`, under
`/results/crossabsense/cv-full-20261202/<property>/`.

**Reproduction limit:** ANARCI, BioPhi, and ScaLoP are unavailable in this image;
Titer uses upstream fallback values for affected descriptors. These scores do
not establish exact paper reproduction. Tm2 does not use those descriptors.

## AbEvolve validation/test diagnostic

Ran the released `v0.9.1` final models on the GDPa1 Tm2/Titer measurements in
`data/processed/paired_chains/{val,test}.csv`, with batch size 1 on Modal (L40S).
**These are not independent held-out scores:** all 90 evaluated measurement rows
have sequence pairs in GDPa1, the released models' training dataset.
Titer also uses fallback descriptors for unavailable ANARCI/BioPhi/ScaLoP tools.

| Split | Property | Measurements | Spearman | Pearson r | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| val | Tm2 | 19 | 0.6035 | 0.5544 | 2.7839 °C | 0.2667 |
| val | Titer | 23 | 0.7619 | 0.6277 | 83.4306 µg/mL | 0.2888 |
| test | Tm2 | 19 | 0.4544 | 0.5661 | 2.9687 °C | 0.1678 |
| test | Titer | 29 | 0.5332 | 0.5163 | 120.7901 µg/mL | 0.2114 |

125 validation and 2,577 test rows are excluded: FLAb and other properties/assays
are outside this evaluation. AUROC/Accuracy do not apply to these regression endpoints.
For an independent benchmark, train decoders using only the AbEvolve training split.

Reproduce from the repository root:

```bash
modal run benchmarks/modal_crossabsense.py::evaluate
```

Run: [Modal, December 3, 2026](https://modal.com/apps/anthonyyunli/main/ap-pEIoTqWAIWrxPkJjMWBr0T).
Local artifacts: `results/crossabsense/eval-20261203T061504Z/`.
The same directory persists under `/results/crossabsense/` on Volume
`crossabsense-data`. `metrics.json` records full precision metrics, split/checkpoint
SHA256 hashes and commands; `*_predictions.csv` contains aligned labels and predictions.

See [inputs, outputs, and tensor shapes](CROSSABSENSE_IO.md) for pipeline usage.
