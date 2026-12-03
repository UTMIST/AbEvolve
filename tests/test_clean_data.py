import csv
import io
import zipfile

import pytest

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
            "Antibody,heavy,light,Tm,Assay/Protocol,Units,fitness\n"
            "mab,ACDEFG,HIKLMN,80\u200b,DSF,°C (Celsius),0\n"
            "mab,ACDEFG,HIKLMN,80,DSC,°C (Celsius),0\n"
            "mab,ACDEFG,HIKLMN,80,DSF,°C (Celsius),0\n"
            "mab,ACDEFG,HIKLMN,<70,DSF,°C (Celsius),0\n",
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
    assert {row["assay_unit"] for row in rows if row["property_name"] == "Tm"} == {"°C"}
    assert {(r["source_dataset"], r["property_name"], r["assay_name"]) for r in rows} == {
        ("GDPa1", "Tm2", "Tm2"),
        ("GDPa1", "Titer", "Titer"),
        ("FLAb", "Tm", "study/Tm/DSF"),
        ("FLAb", "Tm", "study/Tm/DSC"),
        ("FLAb", "Expression_ER", "study/Expression [ER]"),
    }


@pytest.mark.parametrize("paired", [False, True])
def test_splits_preserve_measurements_and_keep_clusters_together(raw_data, tmp_path, paired):
    records = clean_antibodies(raw_data)
    # Three clusters must populate three splits, despite the requested 80/10/10 ratio.
    records = [r._replace(vh_sequence="ACDEFG" + "A" * (i % 3)) for i, r in enumerate(records)]
    clusters = {
        (r.vh_sequence, r.vl_sequence) if paired else r.vh_sequence: i
        for i, r in enumerate(records[:3])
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
            rows = list(reader)
            assert rows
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
    ("DSF - IP #2 (oC)", "Tm"),
    ("Fab Tm by DSF (°C)", "Fab_Tm"),
    ("HEK Titer (mg/L)", "Titer"),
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
