"""Prepare CrossAbSense and run a real Tm2 smoke test on Modal.

Run from the repository root:
    modal run benchmarks/modal_crossabsense.py
"""

import json
from pathlib import Path

import modal
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT / "configs/benchmark/crossabsense.yaml"
    if modal.is_local()
    else Path("/etc/crossabsense.yaml")
)
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
ENCODERS_PATH = (
    ROOT / "external/CrossAbSense/src/encoders"
    if modal.is_local()
    else Path("/opt/CrossAbSense/src/encoders")
)
PRECOMPUTE_PATH = ENCODERS_PATH.parent / "utils/precompute_embeddings.py"

app = modal.App("crossabsense-baseline")

# Prepare the remote environment and clone their code.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/SimonCrouzet/CrossAbSense.git "
        "/opt/CrossAbSense",
        f"git -C /opt/CrossAbSense checkout --detach {CONFIG['upstream_commit']}",
    )
    .run_commands(
        # Make a separate requirements file with compatible tokenizers.
        "sed 's/tokenizers>=0.22.2/tokenizers>=0.21,<0.22/' "
        "/opt/CrossAbSense/requirements.txt "
        "> /opt/CrossAbSense/requirements-inference.txt",

        # Install the dependencies plus tokenizer/parquet support.
        "python -m pip install "
        "-r /opt/CrossAbSense/requirements-inference.txt "
        "sentencepiece pyarrow"
    )
    .run_commands(
        "python -m pip install modal==1.6.4",
    )
    # Overlay our compatibility edits; keep the rest at the pinned commit.
    .add_local_file(
        str(ENCODERS_PATH / "prott5_encoder.py"),
        "/opt/CrossAbSense/src/encoders/prott5_encoder.py",
        copy=True,
    )
    .add_local_file(
        str(ENCODERS_PATH / "esmc_encoder.py"),
        "/opt/CrossAbSense/src/encoders/esmc_encoder.py",
        copy=True,
    )
    .add_local_file(
        str(PRECOMPUTE_PATH),
        "/opt/CrossAbSense/src/utils/precompute_embeddings.py",
        copy=True,
    )
    .add_local_file(
        str(ENCODERS_PATH.parent / "run_cv.py"),
        "/opt/CrossAbSense/src/run_cv.py",
        copy=True,
    )
    .add_local_file(
        str(ENCODERS_PATH.parent / "train.py"),
        "/opt/CrossAbSense/src/train.py",
        copy=True,
    )
    .env({
        "ESM_API_URL": CONFIG["esm_api_url"],
        "HF_HOME": "/data/cache/huggingface",
        "TORCH_HOME": "/data/cache/torch",
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled",
    })
    .add_local_file(str(CONFIG_PATH), "/etc/crossabsense.yaml", copy=True)
    # Required by the authors' scripts/download_dataset.py.
    .pip_install("datasets==3.6.0")
)

volume = modal.Volume.from_name(
    CONFIG["volume"],
    create_if_missing=True,
    version=2,
)


@app.function(
    image=image,
    cpu=CONFIG["cpu"],
    memory=CONFIG["prepare_memory_mb"],
    volumes={"/data": volume},
    timeout=CONFIG["timeout_seconds"],
    secrets=[modal.Secret.from_name(CONFIG["hf_secret"])],
)
def download_models(properties=None):
    """Persist both the checkpoint and its required full-chain reference data."""
    import subprocess
    import sys

    import pandas as pd
    from huggingface_hub import hf_hub_download

    try:
        for property_name in properties or [CONFIG["property"]]:
            subprocess.run(
                [
                    sys.executable, "scripts/download_models.py",
                    "--property", property_name,
                    "--revision", CONFIG["model_revision"],
                    "--models-dir", "/data/models",
                ],
                cwd="/opt/CrossAbSense",
                check=True,
            )
        source = hf_hub_download(
            "ginkgo-datapoints/GDPa1",
            CONFIG["dataset_filename"],
            repo_type="dataset",
            revision=CONFIG["dataset_revision"],
        )
        target = Path("/data/inputs/GDPa1_complete.csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        reference_data = pd.read_csv(source)
        stop_markers_removed = 0
        for column in ("hc_protein_sequence", "lc_protein_sequence"):
            sequences = reference_data[column]
            stop_markers_removed += int(sequences.str.endswith("*").sum())
            reference_data[column] = sequences.str.removesuffix("*")
            if reference_data[column].str.contains("*", regex=False).any():
                raise ValueError(f"Internal stop marker found in {column}; cannot use reference.")
        reference_data.to_csv(target, index=False)
        return {
            "reference_rows": len(reference_data),
            "terminal_stop_markers_removed": stop_markers_removed,
        }
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu=CONFIG["gpu"],
    cpu=CONFIG["cpu"],
    memory=CONFIG["memory_mb"],
    timeout=CONFIG["timeout_seconds"],
    volumes={"/data": volume},
    secrets=[
        modal.Secret.from_name(CONFIG["hf_secret"]),
        modal.Secret.from_name(CONFIG["esm_secret"]),
    ],
)
def smoke_test():
    """Run the upstream prediction CLI on real example antibodies."""
    import importlib.metadata
    import os
    import subprocess
    import sys
    from datetime import datetime, timezone

    import numpy as np
    import pandas as pd
    import torch

    volume.reload()
    if not os.environ.get("FORGE_TOKEN"):
        raise RuntimeError("The esm-api Modal Secret must contain FORGE_TOKEN.")
    if not torch.cuda.is_available():
        raise RuntimeError("The inference function must have a CUDA GPU attached.")

    repository = Path("/opt/CrossAbSense")
    reference = repository / "inputs/GDPa1_complete.csv"
    reference.unlink(missing_ok=True)
    reference.symlink_to("/data/inputs/GDPa1_complete.csv")
    input_path = Path("/data/inputs/tm2_smoke_input.csv")
    sample = pd.read_csv(repository / "inputs/public_mabs_not_in_gdpa1.csv")
    sample = sample.head(CONFIG["sample_size"])
    sample.to_csv(input_path, index=False)
    output_dir = Path("/data/results/crossabsense")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / CONFIG["output_filename"]
    output_path.unlink(missing_ok=True)

    command = [
        sys.executable, "-u", "-m", "src.predict",
        "--input", str(input_path),
        "--model", f"/data/models/{CONFIG['model_directory']}",
        "--output", str(output_path),
        "--batch-size", str(CONFIG["batch_size"]),
        "--device", "cuda",
    ]
    try:
        subprocess.run(command, cwd=repository, check=True)
        predictions = pd.read_csv(output_path)
        prediction_column = f"{CONFIG['property']}_prediction"
        if len(predictions) != len(sample) or not np.isfinite(predictions[prediction_column]).all():
            raise RuntimeError("Smoke test failed: missing or non-finite predictions.")
        manifest = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "config": CONFIG,
            "gpu": torch.cuda.get_device_name(),
            "rows": len(predictions),
            "versions": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "tokenizers", "esm", "pytorch-lightning",
            )},
            "note": "Unlabelled sample inference; this is not a benchmark score.",
        }
        (output_dir / "smoke_manifest.json").write_text(json.dumps(manifest, indent=2))
        return {"csv": output_path.read_text(), "manifest": manifest}
    finally:
        volume.commit()


@app.function(
    image=image.add_local_file(
        str(ROOT / "benchmarks/eval_crossabsense.py") if modal.is_local()
        else "/opt/abevolve/eval_crossabsense.py",
        "/opt/abevolve/eval_crossabsense.py",
    ),
    gpu=CONFIG["gpu"],
    cpu=CONFIG["cpu"],
    memory=CONFIG["memory_mb"],
    timeout=CONFIG["timeout_seconds"],
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name(CONFIG["hf_secret"]),
             modal.Secret.from_name(CONFIG["esm_secret"])],
)
def evaluate_splits(split_csvs, run_name):
    """Run the same evaluator remotely and return its small result files."""
    import subprocess
    import sys

    volume.reload()
    run_dir = Path("/data/results/crossabsense") / run_name
    input_dir = run_dir / "splits"
    input_dir.mkdir(parents=True, exist_ok=False)
    for split, content in split_csvs.items():
        (input_dir / f"{split}.csv").write_text(content)
    try:
        subprocess.run([
            sys.executable, "/opt/abevolve/eval_crossabsense.py",
            "--config", "/etc/crossabsense.yaml",
            "--data-dir", str(input_dir),
            "--reference", "/data/inputs/GDPa1_complete.csv",
            "--models-dir", "/data/models", "--upstream-dir", "/opt/CrossAbSense",
            "--output-dir", str(run_dir), "--device", "cuda",
        ], check=True)
        return {path.name: path.read_text() for path in run_dir.iterdir() if path.is_file()}
    finally:
        volume.commit()


@app.local_entrypoint()
def evaluate(data_dir="data/processed/paired_chains", output_dir="results/crossabsense"):
    """Evaluate both splits: modal run benchmarks/modal_crossabsense.py::evaluate."""
    from datetime import datetime, timezone

    split_csvs = {split: (Path(data_dir) / f"{split}.csv").read_bytes().decode("utf-8")
                 for split in ("val", "test")}
    run_name = datetime.now(timezone.utc).strftime("eval-%Y%m%dT%H%M%SZ")
    download_models.remote(list(CONFIG["evaluation_models"]))
    artifacts = evaluate_splits.remote(split_csvs, run_name)
    destination = Path(output_dir) / run_name
    destination.mkdir(parents=True, exist_ok=False)
    for filename, content in artifacts.items():
        (destination / filename).write_text(content)
    print((destination / "metrics.md").read_text())
    print(f"Saved evaluation artifacts to {destination}")


@app.local_entrypoint()
def main():
    print("Preparing checkpoint and reference data:", download_models.remote())
    result = smoke_test.remote()
    output_dir = ROOT / "results/crossabsense"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / CONFIG["output_filename"]
    output_path.write_text(result["csv"])
    (output_dir / "smoke_manifest.json").write_text(json.dumps(result["manifest"], indent=2))
    print(f"Saved {result['manifest']['rows']} real predictions to {output_path}")
