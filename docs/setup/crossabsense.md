# Run CrossAbSense on Modal

This runs the pretrained **Tm2 model on two example antibodies**. Modal provides
the GPU; your computer only launches the job.

## 1. Set up access

In an activated local Python environment, from the AbEvolve repository root:

```bash
uv pip install modal==1.6.4 PyYAML
modal setup
```

In your Modal workspace, create these **Secrets**:

| Secret name | Variable | Access needed |
| --- | --- | --- |
| `huggingface` | `HF_TOKEN` | Accepted access to the GDPa1 dataset |
| `esm-api` | `FORGE_TOKEN` | ESM-C 6B API access |

## 2. Run

```bash
modal run benchmarks/modal_crossabsense.py
```

The launcher downloads the model and reference data, then runs GPU inference.
Change the GPU, batch size, or sample size in
[`configs/benchmark/crossabsense.yaml`](../../configs/benchmark/crossabsense.yaml).

## 3. Find the results

- **Predictions:** `results/crossabsense/tm2_sample_predictions.csv`
- **Run details:** `results/crossabsense/smoke_manifest.json`
- **Persistent remote files:** Modal Volume `crossabsense-data`, mounted at `/data`.

To use your own antibodies, read the
[CSV formats and tensor shapes](../../benchmarks/CROSSABSENSE_IO.md).

## Evaluate AbEvolve splits

With `val.csv` and `test.csv` in `data/processed/paired_chains/`:

```bash
modal run benchmarks/modal_crossabsense.py::evaluate
```

This runs `benchmarks/eval_crossabsense.py` on Modal with both released models.
Find per-row predictions and `metrics.json` / `metrics.md` under
`results/crossabsense/eval-<timestamp>/`. It scores GDPa1 Tm2 and Titer separately;
other endpoints and sources are excluded. **These sequences overlap the released
models' training data**, so the results are diagnostic, not independent test scores.
