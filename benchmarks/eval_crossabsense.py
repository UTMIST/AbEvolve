"""Evaluate released CrossAbSense models on AbEvolve's paired-chain splits.

    python benchmarks/eval_crossabsense.py --help
    modal run benchmarks/modal_crossabsense.py::evaluate

Only GDPa1 Tm2 (°C) and Titer (µg/mL) match these models' assay conditions.
GDPa1 training overlap means these are diagnostic, not independent scores.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
UNITS = {"Tm2": "°C", "Titer": "µg/mL"}
RENAMES = {"vh_sequence": "vh_protein_sequence", "vl_sequence": "vl_protein_sequence"}


def prepare_input(records, reference, property_name):
    """Select comparable labels and recover known subtypes by exact sequence pair."""
    selected = records.loc[
        (records["source_dataset"] == "GDPa1") & (records["property_name"] == property_name)
    ].copy()
    if selected.empty:
        raise ValueError(f"No GDPa1 {property_name} measurements in this split")
    if not selected["assay_unit"].eq(UNITS[property_name]).all():
        raise ValueError(f"{property_name} requires units {UNITS[property_name]}")
    if not selected["assay_name"].eq(property_name).all():
        raise ValueError(f"{property_name} requires the original GDPa1 assay conditions")
    selected["experimental_value"] = pd.to_numeric(selected["experimental_value"], errors="raise")
    if not np.isfinite(selected["experimental_value"]).all():
        raise ValueError("Experimental values must be finite")
    selected = selected.rename(columns=RENAMES).reset_index(drop=True)
    selected["row_id"] = [f"row_{i}" for i in range(len(selected))]
    selected["antibody_id"] = selected["row_id"]
    keys = list(RENAMES.values())
    for column in keys:
        if selected[column].isna().any() or selected[column].str.strip().eq("").any():
            raise ValueError(f"Missing paired-chain sequence: {column}")
    full_chains = ["hc_protein_sequence", "lc_protein_sequence"]
    metadata = reference[keys + ["hc_subtype", "lc_subtype"] + full_chains].copy()
    for variable, full in zip(keys, full_chains):
        # Source sequences include the cleaved signal peptide and a terminal stop marker.
        mature = []
        for variable_sequence, full_sequence in zip(metadata[variable], metadata[full]):
            if not isinstance(full_sequence, str) or variable_sequence not in full_sequence:
                raise ValueError(f"Reference {full} does not contain its variable domain")
            chain = full_sequence[full_sequence.index(variable_sequence):].removesuffix("*")
            if "*" in chain:
                raise ValueError(f"Internal stop marker in reference {full}")
            mature.append(chain)
        metadata[full] = mature
    metadata = metadata.drop_duplicates()
    if metadata.duplicated(keys).any():
        raise ValueError("Reference contains ambiguous chain metadata for a sequence pair")
    selected = selected.merge(metadata, on=keys, how="left", validate="many_to_one", sort=False)
    if selected[["hc_subtype", "lc_subtype"]].isna().any().any():
        raise ValueError("Some sequence pairs have no GDPa1 subtype metadata")
    return selected


def regression_metrics(actual, predicted):
    """Return null for undefined correlations/R² rather than misleading zeros."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Metrics require equal, nonempty one-dimensional arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite labels and predictions")
    varies = len(actual) > 1 and np.ptp(actual) > 0
    correlates = varies and np.ptp(predicted) > 0
    residual = np.sum((actual - predicted) ** 2)
    return {
        "n": len(actual),
        "spearman": float(spearmanr(actual, predicted).statistic) if correlates else None,
        "pearson_r": float(pearsonr(actual, predicted).statistic) if correlates else None,
        "rmse": float(np.sqrt(residual / len(actual))),
        "r2": float(1 - residual / np.sum((actual - actual.mean()) ** 2)) if varies else None,
    }


def score_predictions(selected, predictions, property_name):
    """Join by unique row ID; never silently drop missing or invalid predictions."""
    column = f"{property_name}_prediction"
    if predictions["row_id"].duplicated().any() or set(predictions["row_id"]) != set(
        selected["row_id"]
    ):
        raise ValueError("Prediction row IDs must match the input exactly, once each")
    scored = selected.merge(
        predictions[["row_id", column]], on="row_id", validate="one_to_one", sort=False,
    )
    return scored, regression_metrics(scored["experimental_value"], scored[column])


def evaluate(data_dir, reference_path, models_dir, upstream_dir, output_dir, model_directories,
             batch_size=1, device="cuda"):
    """Use upstream CLI for inference; save inputs, joined predictions and metrics."""
    data_dir, reference_path, models_dir, upstream_dir, output_dir = map(
        lambda p: Path(p).resolve(),
        (data_dir, reference_path, models_dir, upstream_dir, output_dir),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(reference_path)
    report = {
        "completed_at": None,
        "scope": "GDPa1 Tm2 and Titer; released final checkpoints; training overlap",
        "limitation": "Not an independent held-out benchmark; Titer uses fallback descriptors.",
        "classification": "Not applicable: both endpoints are regression.",
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "splits": {}, "commands": [], "checkpoint_sha256": {},
    }
    (output_dir / "metrics.md").unlink(missing_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    # Validate all four groups before starting expensive inference.
    groups = {}
    for split in ("val", "test"):
        source = data_dir / f"{split}.csv"
        records = pd.read_csv(source)
        report["splits"][split] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "total_rows": len(records), "properties": {},
        }
        for property_name in UNITS:
            groups[split, property_name] = prepare_input(records, reference, property_name)
        report["splits"][split]["excluded_rows"] = len(records) - sum(
            len(groups[split, property_name]) for property_name in UNITS
        )
    for property_name, directory in model_directories.items():
        checkpoint = models_dir / directory / "final.ckpt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {property_name} checkpoint: {models_dir / directory}")
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            report["checkpoint_sha256"][property_name] = digest
    for (split, property_name), selected in groups.items():
        prefix = output_dir / f"{split}_{property_name}"
        input_path, output_path = Path(f"{prefix}_input.csv"), Path(f"{prefix}_raw.csv")
        selected.to_csv(input_path, index=False)
        output_path.unlink(missing_ok=True)
        command = [
            sys.executable, "-u", "-m", "src.predict", "--input", str(input_path),
            "--model", str(models_dir / model_directories[property_name]),
            "--output", str(output_path), "--batch-size", str(batch_size), "--device", device,
        ]
        subprocess.run(command, cwd=upstream_dir, check=True)
        scored, metrics = score_predictions(selected, pd.read_csv(output_path), property_name)
        scored.to_csv(Path(f"{prefix}_predictions.csv"), index=False)
        report["commands"].append(command)
        report["splits"][split]["properties"][property_name] = {
            **metrics, "unit": UNITS[property_name],
            "model_directory": model_directories[property_name],
            "known_GDPa1_sequence_overlap": len(selected),
        }
        (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    lines = [
        "## AbEvolve validation/test diagnostic", "",
        "Released final models on GDPa1 labels from the paired-chain splits. All evaluated",
        "sequence pairs occur in GDPa1, the models' training dataset: **these are not",
        "independent held-out scores**. Other source datasets and endpoints are excluded.",
        "Titer uses fallback descriptors for unavailable ANARCI/BioPhi/ScaLoP tools.", "",
        "| Split | Property | N | Spearman | Pearson r | RMSE | R² |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split, details in report["splits"].items():
        for property_name, metrics in details["properties"].items():
            values = ["N/A" if metrics[key] is None else f"{metrics[key]:.4f}"
                      for key in ("spearman", "pearson_r", "rmse", "r2")]
            values[2] += f" {UNITS[property_name]}"
            lines.append(f"| {split} | {property_name} | {metrics['n']} | "
                         + " | ".join(values) + " |")
    lines += ["", "AUROC/Accuracy do not apply: both endpoints are regression.", "",
              "Per-row predictions, input CSV hashes, and exact commands: `metrics.json`",
              "and `*_predictions.csv` in the run output directory.", ""]
    (output_dir / "metrics.md").write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/paired_chains")
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "data/raw/antibodies/GDPa1_v1.4_20260819.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "external/CrossAbSense/models")
    parser.add_argument("--upstream-dir", type=Path, default=ROOT / "external/CrossAbSense")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/crossabsense/evaluation")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark/crossabsense.yaml")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    import yaml

    config = yaml.safe_load(args.config.read_text())
    report = evaluate(
        args.data_dir, args.reference, args.models_dir, args.upstream_dir,
        args.output_dir, config["evaluation_models"], config["batch_size"], args.device,
    )
    print(json.dumps(report["splits"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
