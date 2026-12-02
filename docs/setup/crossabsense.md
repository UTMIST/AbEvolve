# CrossAbSense on Modal

Run from the AbEvolve repository root:

```bash
source external/CrossAbSense/.venv/bin/activate
modal run benchmarks/modal_crossabsense.py
```

The local launcher needs `modal==1.6.4` and `PyYAML`. The remote image uses Python
3.12 and installs the inference dependencies. All run settings live in
`configs/benchmark/crossabsense.yaml`.

The wrapper handles Modal's image, Secrets, Volume, and copying results back.
CrossAbSense handles model downloading (`scripts/download_models.py`), chain
reconstruction, checkpoint loading, encoding, prediction, and converting outputs
back to the experimental scale (`src/predict.py`). We do not maintain a second
implementation of those steps. The compatibility fixes live directly in
`external/CrossAbSense/src/encoders/prott5_encoder.py` and `esmc_encoder.py`.
Modal clones the pinned upstream commit and copies these two local files into
the image. The original `requirements.txt` remains unchanged.

The selected Modal workspace needs these Secrets:

- `huggingface`: `HF_TOKEN` from a Hugging Face account with approved GDPa1 access.
- `esm-api`: `FORGE_TOKEN` with ESM-C 6B access.

The launcher first prepares the checkpoint and reference data on CPU, then runs
Tm2 inference on an L40S GPU. It uses two real antibodies from the upstream
example CSV, checks that both predictions are finite, and saves the CSV and a
run manifest locally in `results/crossabsense/`. Remote copies and model caches
persist in the `crossabsense-data` Volume under `/results/crossabsense` and
`/cache`. The GDPa1 CSV is reference data for reconstructing constant regions;
it is not an independent test set for these pretrained weights.

To inspect the inference environment interactively:

```bash
modal shell benchmarks/modal_crossabsense.py::smoke_test
```

The repository is at `/opt/CrossAbSense`, the model is at
`/data/models/Tm2_3595cc57`, and the reference CSV is at
`/data/inputs/GDPa1_complete.csv`. The launcher creates the expected repository
reference-data symlink when running inference.

For manual prediction commands in a fresh shell, establish that symlink first:

```bash
cd /opt/CrossAbSense
ln -sf /data/inputs/GDPa1_complete.csv inputs/GDPa1_complete.csv
```

## Compatibility fixes

- Check out the pinned upstream commit before reading its requirements; also pin
  the model release and reference dataset revision. Dependencies retain upstream's
  version ranges, so this is not a fully locked environment.
- Resolve the upstream tokenizer constraint conflict using `tokenizers>=0.21,<0.22`.
- Include SentencePiece and PyArrow, which upstream's requirements omit.
- Strip terminal `*` stop markers from reference full-chain sequences; they are
  not amino-acid residues and the current ESM API rejects them. Internal stop
  markers cause preparation to fail instead of being silently deleted.
- Point the ESM-C client at `https://biohub.ai`; the old Forge endpoint returns
  HTTP 410 following its November 28, 2026 shutdown.
- Use `T5EncoderModel` and `T5Tokenizer(do_lower_case=False)` for ProtT5,
  matching upstream's `src/utils/precompute_embeddings.py` training path.
  The original live loader's fast-tokenizer conversion fails for this model.
- Move ESM API embeddings onto the model's device before combining them with
  GPU ProtT5 embeddings. Otherwise the upstream fusion fails with mixed CPU/GPU
  tensors.

The checkpoint is not retrained or altered. These fixes enable inference;
the smoke test does not establish agreement with the paper's benchmark scores.
Final validation/test metrics require labelled, appropriately held-out data.

The pinned repository supplies no dependency lockfile or Conda environment file;
its setup script runs `pip install -r requirements.txt`. A failed fresh resolution
does not establish that the authors' previously installed environment failed.
Here, ESM 3.2.3 constrains Transformers below 4.48.2, whose compatible tokenizer
versions conflict with the declared `tokenizers>=0.22.2`. The tested environment
uses Transformers 4.48.1 and tokenizers 0.21.4. We retain the authors' ESM pin and
record our installed versions rather than claiming to recover their original
training environment.

The local encoder edits provide the ProtT5 loader, ESM device, and API endpoint
fixes above. The endpoint defaults to Biohub and can be overridden with
`ESM_API_URL`; Modal sets it from the YAML configuration. Keep these edited files
when sharing this setup: a fresh upstream clone alone will not include them.
Upstream's cache builder already uses the appropriate T5
classes, but its cache builder stores separate encoder entries while the
prediction CLI expects this model's combined `esmc_6b+prott5` entry. The CLI also
initializes live encoders when loading the checkpoint. Switching to that route
therefore does not remove the loader fix without further adaptation; we keep
the working live CLI rather than adding another pipeline.

For the next deliverable, upstream already provides all four regression metrics
in `src/utils/metrics.py:compute_metrics`. The AbEvolve evaluator should adapt our
CSV schema, check labels/units and training overlap, call the existing prediction
path, and evaluate each split separately. The final benchmark must also resolve
the missing training-padding metadata.
