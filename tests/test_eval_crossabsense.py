"""Protect label alignment, assay selection, and metric validity."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import eval_crossabsense as evaluator


@pytest.fixture
def records():
    return pd.DataFrame({
        "antibody_name": ["a", "b", "c"],
        "vh_sequence": ["AAA", "CCC", "DDD"],
        "vl_sequence": ["EEE", "FFF", "GGG"],
        "property_name": ["Tm2", "Tm2", "Tm2"],
        "experimental_value": [1., 2., 3.],
        "assay_unit": ["°C"] * 3,
        "source_dataset": ["GDPa1"] * 3,
        "assay_name": ["Tm2"] * 3,
        "cluster_id": [1, 2, 3],
    })


@pytest.fixture
def reference(records):
    result = records[["vh_sequence", "vl_sequence"]].rename(columns={
        "vh_sequence": "vh_protein_sequence", "vl_sequence": "vl_protein_sequence",
    }).assign(hc_subtype="IgG1", lc_subtype="Kappa")
    result["hc_protein_sequence"] = "SIGNAL" + result["vh_protein_sequence"] + "END*"
    result["lc_protein_sequence"] = "SIGNAL" + result["vl_protein_sequence"] + "END*"
    return result


def test_supplies_known_mature_chains_without_signal_peptide_or_stop(records, reference):
    selected = evaluator.prepare_input(records, reference, "Tm2")
    assert selected["hc_protein_sequence"].tolist() == ["AAAEND", "CCCEND", "DDDEND"]
    assert selected["lc_protein_sequence"].tolist() == ["EEEEND", "FFFEND", "GGGEND"]


def test_selects_matching_assay_and_recovers_subtypes(records, reference):
    other = records.copy().assign(source_dataset="FLAb")
    selected = evaluator.prepare_input(pd.concat([records, other]), reference, "Tm2")
    assert len(selected) == 3
    assert selected["row_id"].is_unique
    assert selected["hc_subtype"].tolist() == ["IgG1"] * 3
    assert selected["antibody_name"].tolist() == ["a", "b", "c"]


@pytest.mark.parametrize("column,value", [
    ("vh_sequence", "UNKNOWN"), ("assay_unit", "ratio"),
    ("experimental_value", np.nan), ("vl_sequence", ""),
    ("assay_name", "Tm2/nanoDSF/2C_min"),
])
def test_rejects_unusable_labels_or_metadata(records, reference, column, value):
    records.loc[0, column] = value
    with pytest.raises(ValueError):
        evaluator.prepare_input(records, reference, "Tm2")


def test_rejects_ambiguous_subtypes(records, reference):
    reference = pd.concat([reference, reference.iloc[:1].assign(hc_subtype="IgG4")])
    with pytest.raises(ValueError, match="ambiguous"):
        evaluator.prepare_input(records, reference, "Tm2")


def test_aligns_predictions_by_row_id(records, reference):
    selected = evaluator.prepare_input(records, reference, "Tm2")
    predictions = selected[["row_id"]].assign(Tm2_prediction=[2., 1., 4.]).iloc[::-1]
    scored, metrics = evaluator.score_predictions(selected, predictions, "Tm2")
    assert scored["Tm2_prediction"].tolist() == [2., 1., 4.]
    assert metrics == pytest.approx({
        "n": 3, "spearman": .5, "pearson_r": 3 / np.sqrt(21), "rmse": 1., "r2": -.5,
    })


@pytest.mark.parametrize("kind", ["missing", "duplicate", "nonfinite"])
def test_rejects_missing_duplicate_or_nonfinite_predictions(records, reference, kind):
    selected = evaluator.prepare_input(records, reference, "Tm2")
    predictions = selected[["row_id"]].assign(Tm2_prediction=[1., 2., 3.])
    if kind == "missing":
        predictions = predictions.iloc[:2]
    elif kind == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]])
    else:
        predictions.loc[0, "Tm2_prediction"] = np.inf
    with pytest.raises(ValueError):
        evaluator.score_predictions(selected, predictions, "Tm2")


def test_undefined_metrics_are_null_and_finite_errors_remain():
    assert evaluator.regression_metrics([1.], [2.]) == {
        "n": 1, "spearman": None, "pearson_r": None, "rmse": 1., "r2": None,
    }
    result = evaluator.regression_metrics([1., 1.], [2., 2.])
    assert result["spearman"] is result["pearson_r"] is result["r2"] is None
    assert result["rmse"] == 1.


def test_evaluates_both_splits_through_upstream_cli(tmp_path, records, reference):
    """A tiny stand-in isolates orchestration from GPU/API-dependent model inference."""
    import json

    data_dir, upstream, models, output = [tmp_path / name for name in
                                         ("data", "upstream", "models", "output")]
    data_dir.mkdir()
    (upstream / "src").mkdir(parents=True)
    (upstream / "src/__init__.py").write_text("")
    (upstream / "src/predict.py").write_text('''
import argparse
from pathlib import Path
import pandas as pd
p = argparse.ArgumentParser()
for arg in ("input", "output", "model", "batch-size", "device"):
    p.add_argument("--" + arg)
args = p.parse_args()
data = pd.read_csv(args.input)
prop = Path(args.model).name.split("_")[0]
data[prop + "_prediction"] = data["experimental_value"] + 1
data.iloc[::-1].to_csv(args.output, index=False)
''')
    reference["hc_protein_sequence"] = "SIGNAL" + reference["vh_protein_sequence"] + "END*"
    reference["lc_protein_sequence"] = "SIGNAL" + reference["vl_protein_sequence"] + "END*"
    reference_path = tmp_path / "reference.csv"
    reference.to_csv(reference_path, index=False)
    directories = {"Tm2": "Tm2_example", "Titer": "Titer_example"}
    for directory in directories.values():
        (models / directory).mkdir(parents=True)
        (models / directory / "final.ckpt").write_bytes(b"stand-in checkpoint")
    for split in ("val", "test"):
        pd.concat([records, records.assign(property_name="Titer", assay_name="Titer",
                                          assay_unit="µg/mL")]).to_csv(
            data_dir / f"{split}.csv", index=False,
        )
    report = evaluator.evaluate(data_dir, reference_path, models, upstream, output, directories,
                                device="cpu")
    assert report["completed_at"]
    assert json.loads((output / "metrics.json").read_text()) == report
    for split in ("val", "test"):
        for prop in directories:
            assert report["splits"][split]["properties"][prop]["rmse"] == 1.
            assert len(pd.read_csv(output / f"{split}_{prop}_predictions.csv")) == 3
    assert "not\nindependent held-out" in (output / "metrics.md").read_text()
