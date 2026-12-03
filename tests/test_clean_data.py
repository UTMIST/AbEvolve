import csv
import io
import zipfile
from collections import Counter

import pytest

from src import clean_data
from src.clean_data import clean_antibodies, read_flab, write_antibody_splits


@pytest.fixture
def raw_data(tmp_path):
    fields = [
        "antibody_name", "vh_protein_sequence", "vl_protein_sequence",
        "Titer", "Tonset", "Tm1", "Tm2",
    ]
    rows = [
        ("mab", "ACDEFG", "HIKLMN", "12", "", "", "80"),
        ("mab", "ACDEFG", "HIKLMN", "12", "", "", "80"),
        ("bad", "ACD*", "", "nan", "inf", "", "80"),
    ]
    with (tmp_path / "GDPa1_v1.4_20260819.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)

    with zipfile.ZipFile(tmp_path / "FLAb-main.zip", "w") as archive:
        archive.writestr(
            "FLAb-main/data/thermostability/study.csv",
            "Antibody,heavy,light,Tm,Assay/Protocol,fitness\n"
            "mab,ACDEFG,HIKLMN,80,DSF,0\n"
            "mab,ACDEFG,HIKLMN,80,DSC,0\n"
            "mab,ACDEFG,HIKLMN,80,DSF,0\n",
        )
        archive.writestr(
            "FLAb-main/data/expression/study.csv",
            "heavy,light,Expression [ER],fitness\n ac defg ,hiklmn,2,0\n",
        )
    return tmp_path


def test_cleaning_preserves_distinct_assays(raw_data):
    records = clean_antibodies(raw_data)
    output = io.StringIO()
    csv.writer(output).writerows(records)
    rows = list(csv.DictReader(io.StringIO(output.getvalue()), fieldnames=(
        "antibody_name", "vh_sequence", "vl_sequence", "property_name",
        "experimental_value", "assay_unit", "source_dataset", "assay_name",
    )))

    assert len(rows) == 5  # Duplicates and corrupt entries are removed.
    assert {row["vh_sequence"] for row in rows} == {"ACDEFG"}
    assert {row["vl_sequence"] for row in rows} == {"HIKLMN"}
    assert {(r["source_dataset"], r["property_name"], r["assay_name"]) for r in rows} == {
        ("GDPa1", "Tm2", "Tm2"),
        ("GDPa1", "Titer", "Titer"),
        ("FLAb", "Tm", "study/Tm/DSF"),
        ("FLAb", "Tm", "study/Tm/DSC"),
        ("FLAb", "Expression_ER", "study/Expression [ER]"),
    }


@pytest.mark.parametrize("paired", [False, True])
def test_split_csv_schema_and_cluster_integrity(raw_data, tmp_path, paired):
    records = clean_antibodies(raw_data)
    # Distinct chains represent clusters; two measurements share the first chain.
    records = [r._replace(vh_sequence="ACDEFG" + "A" * i) for i, r in enumerate(records)]
    clusters = {
        (r.vh_sequence, r.vl_sequence) if paired else r.vh_sequence: i
        for i, r in enumerate(records)
    }
    records.append(records[0]._replace(experimental_value=999))
    out = tmp_path / "processed"
    out.mkdir()
    write_antibody_splits(records, clusters, out, (0.8, 0.1, 0.1), 42, paired=paired)

    written = []
    seen_clusters = set()
    for split in ("train", "val", "test"):
        with (out / f"{split}.csv").open() as file:
            reader = csv.DictReader(file)
            assert reader.fieldnames == [
                "antibody_name", "vh_sequence", "vl_sequence", "property_name",
                "experimental_value", "assay_unit", "source_dataset", "assay_name", "cluster_id",
            ]
            rows = list(reader)
            cluster_ids = {int(row["cluster_id"]) for row in rows}
            assert not seen_clusters & cluster_ids
            seen_clusters.update(cluster_ids)
            written.extend(rows)
    assert len(written) == len(records)
    assert seen_clusters == set(clusters.values())
    assert all(row["source_dataset"] and row["assay_name"] for row in written)
    for row in written:
        key = (row["vh_sequence"], row["vl_sequence"]) if paired else row["vh_sequence"]
        assert int(row["cluster_id"]) == clusters[key]


@pytest.mark.parametrize(("column", "expected"), [
    ("Tm1 (nanoDSF)", "Tm1"),
    ("Tm1 (C) IgG Thermostability", "Tm1"),
    ("Tm2", "Tm2"),
    ("Tonset", "Tonset"),
    ("Tm", "Tm"),
    ("Tm measurement", "Tm"),
    ("Tm (C) rep1", "Tm"),
    ("DSF - IP #1 (oC)", "Tm"),
    ("DSF - IP #2 (oC)", "Tm"),
    ("Fab Tm by DSF (°C)", "Fab_Tm"),
    ("Expression (µg/mL)", "Titer"),
    ("HEK Titer (mg/L)", "Titer"),
    ("Expression [ER]", "Expression_ER"),
    ("enrichment ratio", "Expression_ER"),
])
def test_flab_property_names(tmp_path, column, expected):
    category = "expression" if expected in {"Titer", "Expression_ER"} else "thermostability"
    with zipfile.ZipFile(tmp_path / "FLAb-main.zip", "w") as archive:
        archive.writestr(
            f"FLAb-main/data/{category}/study.csv",
            f"heavy,light,{column}\nACDEFG,HIKLMN,80\n",
        )
    row, = read_flab(tmp_path)
    assert row[3] == expected


@pytest.mark.parametrize("paired", [False, True])
def test_three_clusters_populate_every_split(raw_data, tmp_path, paired):
    base = clean_antibodies(raw_data)[0]._replace(property_name="Tm2")
    records = [base._replace(vh_sequence=aa * 20) for aa in "ACD"]
    clusters = {
        (r.vh_sequence, r.vl_sequence) if paired else r.vh_sequence: i
        for i, r in enumerate(records)
    }
    output = tmp_path / "splits"
    output.mkdir()
    write_antibody_splits(records, clusters, output, (.8, .1, .1), 42, paired=paired)
    for split in ("train", "val", "test"):
        with (output / f"{split}.csv").open() as file:
            assert len(list(csv.DictReader(file))) == 1


def test_refinement_improves_loss_without_leaving_a_better_single_move():
    clusters = {
        i: Counter(Tm2=tm2, Titer=titer)
        for i, (tm2, titer) in enumerate([(7, 1), (5, 1), (6, 2), (0, 4), (6, 6), (1, 0), (0, 6)])
    }
    fractions = (.8, .1, .1)
    splits = clean_data.assign_clusters(clusters, fractions, 42)
    assert all(splits)
    assert sorted(cid for split in splits for cid in split) == list(clusters)
    totals = Counter()
    for cluster in clusters.values():
        totals.update(cluster)

    def loss(assignment):
        result = 0
        for fraction, ids in zip(fractions, assignment):
            counts = Counter()
            for cid in ids:
                counts.update(clusters[cid])
            result += sum((counts[prop] / n - fraction) ** 2 for prop, n in totals.items())
        return result

    final_loss = loss(splits)
    assert final_loss <= .0462 + 1e-12  # Initial greedy loss for this fixture is .0592.
    for source, ids in enumerate(splits):
        if len(ids) == 1:
            continue
        for cid in ids:
            for destination in range(3):
                if destination == source:
                    continue
                trial = [list(split) for split in splits]
                trial[source].remove(cid)
                trial[destination].append(cid)
                assert loss(trial) >= final_loss - 1e-12


@pytest.mark.parametrize(("value", "expected"), [
    ("79.52\u200b", 79.52),
    (" \ufeff70.60\u200b ", 70.60),
    ("70\u200b.60", None),
    ("<70", None),
    ("nan", None),
    ("inf", None),
    (None, None),
])
def test_numeric_export_padding(value, expected):
    assert clean_data.parse_number(value) == expected


def test_explicit_celsius_unit_is_standardized():
    assert clean_data.flab_unit("Tm", {"Units": "°C (Celsius)"}) == "°C"


def test_property_coverage_counts_clusters_not_measurements(raw_data, tmp_path, capsys):
    base = clean_antibodies(raw_data)[0]._replace(property_name="Tm2")
    records = [
        base._replace(vh_sequence="A" * 20, experimental_value=80),
        base._replace(vh_sequence="A" * 20, experimental_value=81),
        base._replace(vh_sequence="C" * 20, experimental_value=82),
        base._replace(vh_sequence="D" * 20, property_name="Titer"),
    ]
    clusters = {aa * 20: i for i, aa in enumerate("ACD")}
    output = tmp_path / "coverage"
    output.mkdir()
    write_antibody_splits(records, clusters, output, (.8, .1, .1), 42)
    message = capsys.readouterr().out
    assert "Tm2: 2 clusters;" in message
    assert "Tm2 has too few clusters to cover every split" in message
