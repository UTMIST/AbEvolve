# CrossAbSense: inputs, outputs, and tensor shapes

CrossAbSense uses a **separate model for each property**:

| Goal | Model directory | Prediction column | Units |
| --- | --- | --- | --- |
| Thermostability | `Tm2_3595cc57` | `Tm2_prediction` | °C |
| Expression yield | `Titer_3595cc57` | `Titer_prediction` | µg/mL |

```text
paired sequences → protein embeddings (+ Titer descriptors) → decoder → property
```

The shapes below describe these released configurations. See
[Modal setup](../docs/setup/crossabsense.md) for access and the example run.

## 1. Prepare the input CSV

One row represents one antibody. Use these columns:

| Column | Contents |
| --- | --- |
| `antibody_id` | Identifier carried through to the output |
| `vh_protein_sequence` | Heavy-chain variable-domain amino-acid sequence |
| `vl_protein_sequence` | Light-chain variable-domain amino-acid sequence |
| `hc_subtype` | Heavy-chain subtype: `IgG1`, `IgG2`, or `IgG4` |
| `lc_subtype` | Light-chain subtype: `Kappa` or `Lambda` |

Both models need **mature full chains**. CrossAbSense reconstructs these from the variable
domains and subtype-specific constant regions in `inputs/GDPa1_complete.csv`.
Alternatively, supply known mature sequences in `hc_protein_sequence` and
`lc_protein_sequence`; keep the variable-domain columns too, as the CLI requires
them. Embedded mature chains exclude the signal peptide and terminal `*` marker.

**Adapting AbEvolve splits:** rename `antibody_name` → `antibody_id`,
`vh_sequence` → `vh_protein_sequence`, and `vl_sequence` →
`vl_protein_sequence` when those fields contain variable domains. The processed
GDPa1 rows omit subtypes: recover them from source metadata using the sequence
pair, or supply known full chains. Do not guess missing subtypes.

Select `source_dataset=GDPa1` with `property_name=Tm2` for thermostability or
`property_name=Titer` for expression. Keep a unique row ID and experimental value
for evaluation; labels are not required for inference.
Other expression assays are not automatically equivalent to GDPa1 Titer.
The clustered CSVs also retain `cluster_id`; keep each cluster in one partition.
Cluster IDs are scoped to a clustering run and mode (heavy-only or paired-chain).

## 2. Run inference and read the output

For the standardized AbEvolve splits, run from the repository root:

```bash
modal run benchmarks/modal_crossabsense.py::evaluate
```

The evaluator selects GDPa1 Tm2/Titer measurements, restores known mature chains
and subtypes by exact sequence pair, and invokes upstream `src.predict` four times
(one per property/split). Outputs in `results/crossabsense/eval-<timestamp>/`:
`*_predictions.csv` preserves labels and row IDs; `metrics.json` / `metrics.md`
contains Spearman, Pearson r, RMSE and R². GDPa1 overlaps the released models'
training data; these are diagnostic scores. FLAb and other endpoints are excluded.

With the adapted CSV on the Modal Volume, run inside the configured Modal shell:

```bash
cd /opt/CrossAbSense
ln -sf /data/inputs/GDPa1_complete.csv inputs/GDPa1_complete.csv

python scripts/download_models.py --property Titer --revision v0.9.1 \
  --models-dir /data/models

python -m src.predict \
  --input /data/inputs/val_crossabsense.csv \
  --models /data/models/Tm2_3595cc57 /data/models/Titer_3595cc57 \
  --output /data/val_predictions.csv \
  --batch-size 1 --device cuda
```

**Output:** the original columns plus `Tm2_prediction` and `Titer_prediction`,
in input order. `N` antibodies produce `N` values per property. Compare each
column to its matching experimental labels and units. The CLI reverses Tm2's
z-score transform and Titer's log + z-score transform; both CSV columns are on
their original experimental scales.

## 3. Understand the tensor shapes

`B` = batch size. `T_H` / `T_L` = padded heavy/light token lengths, including
special tokens. Heavy and light remain **separate tensors** throughout encoding.

Each chain follows its model's path:

| Stage | Thermostability: Tm2 | Expression: Titer |
| --- | --- | --- |
| Encoders | ESM-C 6B + ProtT5 | ESM-C 6B |
| Heavy / light decoder inputs | `(B,T_H,3584)` / `(B,T_L,3584)` | `(B,T_H,2560)` / `(B,T_L,2560)` |
| Projected chains | `(B,T_H,768)` / `(B,T_L,768)` | `(B,T_H,1536)` / `(B,T_L,1536)` |
| Pooled vector per chain | `(B,768)` | `(B,1536)` |
| Additional antibody features | None | `(B,33)` |
| Decoder output | `(B,1)` | `(B,1)` |

Titer's 33 scalar descriptors are extracted from the sequence pair and injected
into the output head. They include germline/CDR, humanness, canonical-structure,
and sequence features. Missing annotation tools trigger upstream sentinel values;
our current image lacks ANARCI, BioPhi, and ScaLoP, so those descriptor values
are incomplete. Input shapes alone do not establish paper-level reproduction.

Inference flattens batch predictions into `(N,)` per property and reverses the
target transform. In the measured inference runs, activations/features were
`float32` on the GPU; token IDs and attention masks were `int64`.

**Concrete example:** lecanemab's mature HC has 453 residues; its LC has 219.
ESM-C adds two token positions, ProtT5 adds one. At batch size 1:

```text
Heavy: ESM-C (1,455,2560) + ProtT5 (1,454,1024) → fused (1,455,3584)
Light: ESM-C (1,221,2560) + ProtT5 (1,220,1024) → fused (1,221,3584)

Tm2:  project each chain to 768 features/token → pool → combine → (1,1)
Titer: ESM-C only → project to 1536 → pool → combine + (1,33) features → (1,1)
```

Fusion zero-pads the shorter token axis, then concatenates features:
`2560 + 1024 = 3584`. Token length is different from residue length.

Keep batch size **1** for this baseline: training-padding metadata is unavailable,
and upstream falls back to batch-maximum padding. Equivalence across batch sizes
has not been verified.

## 4. Optional: save embeddings for reuse

Run from the upstream repository directory:

```bash
python -m src.utils.precompute_embeddings \
  --input /data/inputs/val_crossabsense.csv \
  --encoder esmc_6b --full-chain \
  --output-dir /data/embeddings --device cuda
```

For Tm2, repeat with `--encoder prott5`; Titer only needs the ESM-C cache.
`--full-chain` selects mature chains; omitting it embeds variable domains.
Full-chain mode also reads the GDPa1 reference.

Each encoder produces a `.pt` dictionary and `.json` metadata file. Filenames
include the input stem, encoder, `_fullchain`, and input checksum. The dictionary
stores one **CPU float32** tensor per unique chain sequence, without a batch axis:

```python
{
    "VH:<heavy sequence>": tensor,  # (token_length, encoder_features)
    "VL:<light sequence>": tensor,
}
```

For the example HC, saved shapes are `(455,2560)` and `(454,1024)`. Keys stay
`VH:` / `VL:` even in full-chain mode.

**CSV inference recomputes embeddings.** These per-encoder files are not the
unified prediction-cache format accepted by `predict.py --input cache.pt`, which
expects `metadata`, `sequences`, and `embeddings`. Do not pass a raw encoder
cache directly to that interface.

## Train with cross-validation

`python scripts/download_dataset.py` writes the upstream wide GDPa1 table to
`inputs/GDPa1_complete.csv`: sequences, subtypes, assay columns, and fold IDs.
The downloaded table has 246 rows; 193 have Tm2 labels and 239 have Titer labels.
The raw download contains terminal `*` markers in full-chain sequences. On Modal,
reuse the launcher's cleaned `/data/inputs/GDPa1_complete.csv` through the symlink
above; downloading again to that symlink would overwrite the cleaned reference.

Before training, put full-chain encoder caches in `inputs/embeddings/` (or link
that directory to the Volume). Upstream finds them using the source CSV checksum.
For Titer, also precompute descriptors:

```bash
python scripts/precompute_antibody_features.py inputs/GDPa1_complete.csv \
  --full-chain --output-dir inputs/antibody_features

python -m src.run_cv --config src/config/default_config.yaml \
  --properties Tm2 Titer --gpus 1 --n_folds 5
```

CV trains on four GDPa1 folds and validates on the fifth, then trains a final
model on all labelled rows. Protein encoders stay frozen; training updates the
property decoder using saved embeddings. Target/descriptor normalization is fitted
within each training fold. The stock settings allow 50 Tm2 epochs and 100 Titer epochs,
with early stopping. Each model outputs `fold0.ckpt`–`fold4.ckpt`, `final.ckpt`,
per-fold epoch metrics, and `cv_results.json` under `models/<property>_<config>/`.
CV scores use the upstream GDPa1 folds. Evaluate AbEvolve validation/test CSVs
separately with `predict.py`.

Training batches contain `heavy_sequences` and `light_sequences` (lists of
strings), `antibody_ids`, and transformed `targets (B,)`. Titer also includes
`antibody_features (B,33)`. Recorded first training batches were:

| Model | Heavy encoder output | Light encoder output | Decoder output |
| --- | --- | --- | --- |
| Tm2, `B=16` | `(16,454,3584)` | `(16,221,3584)` | `(16,1)` |
| Titer, `B=64` | `(64,457,2560)` | `(64,222,2560)` | `(64,1)` |

Token lengths vary with the batch. Cached encoder outputs are `float32`;
mixed-precision training uses `float16` for projections and decoder outputs.

Verified on Modal for both properties: full-dataset precomputation, pretrained
inference, five-fold CV, and final-model training.

