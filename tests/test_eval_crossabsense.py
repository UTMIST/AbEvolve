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


def test_selects_matching_assay_and_recovers_mature_chains(records, reference):
    other = records.copy().assign(source_dataset="FLAb")
    selected = evaluator.prepare_input(pd.concat([records, other]), reference, "Tm2")
    assert len(selected) == 3
    assert selected["row_id"].is_unique
    assert selected["hc_subtype"].tolist() == ["IgG1"] * 3
    assert selected["antibody_name"].tolist() == ["a", "b", "c"]
    assert selected["hc_protein_sequence"].tolist() == ["AAAEND", "CCCEND", "DDDEND"]
    assert selected["lc_protein_sequence"].tolist() == ["EEEEND", "FFFEND", "GGGEND"]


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
