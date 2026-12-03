"""Clean the datasets and create cluster-aware antibody splits.

Run with --paired-only to use CD-HIT-2D for separate heavy/light comparisons.
Both chains must match the same representative at the configured threshold.
Representative-based clustering does not check every pair across splits.
"""

import argparse
import csv
import hashlib
import io
import math
import random
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import NamedTuple

COLUMNS = (
    "antibody_name",
    "vh_sequence",
    "vl_sequence",
    "property_name",
    "experimental_value",
    "assay_unit",
    "source_dataset",
    "assay_name",
    "cluster_id",
)


class Measurement(NamedTuple):
    antibody_name: str
    vh_sequence: str
    vl_sequence: str
    property_name: str
    experimental_value: float
    assay_unit: str
    source_dataset: str
    assay_name: str


GDP_ASSAYS = {
    "Titer": "µg/mL",
    "Tonset": "°C",
    "Tm1": "°C",
    "Tm2": "°C",
}

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYXBZJUO")
FLAB_METADATA = {
    "heavy", "light", "fitness", "Antibody", "HC_mut", "LC_mut",
    "Design", "format", "Units", "Assay/Protocol", "Origin", "Tm Type",
}
SPLIT_NAMES = ("train", "val", "test")
CD_HIT_SETTINGS = (
    "-c", "0.80",   # Require 80% sequence identity.
    "-n", "5",
    "-aL", "0.80",  # Require 80% alignment coverage of each sequence.
    "-aS", "0.80",
    "-d", "0",
    "-M", "1500",
)


def find_input(raw_dir, filename):
    matches = sorted(raw_dir.rglob(filename))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one file named {filename} inside {raw_dir}. "
            f"Found {len(matches)}."
        )
    return matches[0]


def read_zipped_csv(archive, member):
    with archive.open(member) as binary_file:
        with io.TextIOWrapper(binary_file, encoding="utf-8-sig", newline="") as text_file:
            yield from csv.DictReader(text_file)


def parse_number(value):
    if isinstance(value, str):
        # Some exported cells contain invisible padding around valid numbers.
        value = value.strip().strip("\u200b\ufeff").strip()
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def clean_sequence(value):
    return "".join((value or "").split()).upper()


def read_gdpa1(raw_dir):
    path = find_input(raw_dir, "GDPa1_v1.4_20260819.csv")

    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            # One antibody can have several distinct measurements.
            for assay, unit in GDP_ASSAYS.items():
                yield (
                    row["antibody_name"],
                    row["vh_protein_sequence"],
                    row["vl_protein_sequence"],
                    assay,
                    row[assay],
                    unit,
                    "GDPa1",
                    assay,
                )


def flab_property(column):
    """Normalize endpoint labels without inferring a melting transition."""
    if column in {"Expression [ER]", "enrichment ratio"}:
        return "Expression_ER"
    if column in {"Expression (µg/mL)", "HEK Titer (mg/L)"}:
        return "Titer"
    if column.startswith("Fab Tm "):
        return "Fab_Tm"
    if column.startswith("DSF - IP "):
        return "Tm"
    endpoint = column.split()[0]
    if endpoint in {"Tm1", "Tm2", "Tonset", "Tm"}:
        return endpoint
    raise ValueError(f"Unrecognized FLAb property: {column}")


def flab_unit(column, row):
    if any(marker in column for marker in ("(°C)", "(C)", "(oC)")):
        return "°C"
    if column in {"Expression [ER]", "enrichment ratio"}:
        return "ratio"
    if column == "Expression (µg/mL)":
        return "µg/mL"
    if column == "HEK Titer (mg/L)":
        return "mg/L"
    unit = row.get("Units") or "unreported"
    return "°C" if unit == "°C (Celsius)" else unit


def read_flab(raw_dir):
    path = find_input(raw_dir, "FLAb-main.zip")

    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            source = Path(member)
            if source.suffix != ".csv" or source.parent.parent.name != "data":
                continue
            if source.parent.name not in {"expression", "thermostability"}:
                continue

            for row in read_zipped_csv(archive, member):
                assay_columns = row.keys() - FLAB_METADATA
                if len(assay_columns) != 1:
                    raise ValueError(f"Check the assay columns in {member}")

                column = assay_columns.pop()
                if column.startswith("DLS"):
                    continue  # This measures polydispersity

                # Keep study/protocol details separate from the standardized endpoint.
                assay_name = "/".join(filter(None, (
                    source.stem, column,
                    row.get("Tm Type"), row.get("Assay/Protocol"),
                )))

                yield (
                    row.get("Antibody", ""),
                    row["heavy"],
                    row.get("light", ""),
                    flab_property(column),
                    row[column],
                    flab_unit(column, row),
                    "FLAb",
                    assay_name,
                )


def clean_antibodies(raw_dir):
    records = set()
    counts = Counter()

    rows = chain(read_gdpa1(raw_dir), read_flab(raw_dir))
    for name, vh, vl, prop, raw_value, unit, source, assay in rows:
        vh, vl = clean_sequence(vh), clean_sequence(vl)
        value = parse_number(raw_value)
        if value is None or not vh or set(vh + vl) - AMINO_ACIDS:
            counts["invalid or missing"] += 1
            continue

        # Give unnamed sequences a reproducible ID.
        name = name.strip() or "seq_" + hashlib.sha256(f"{vh}|{vl}".encode()).hexdigest()[:16]
        record = Measurement(name, vh, vl, prop, value, unit, source, assay)
        if record in records:
            counts["duplicate"] += 1
        records.add(record)

    print(f"Retained {len(records)} antibody measurements.")
    print("Removed:", dict(counts))
    return sorted(records)


def cluster_heavy_chains(records, work_dir, executable):
    chains = sorted({record.vh_sequence for record in records})
    fasta_path = work_dir / "heavy.fa"
    cluster_path = work_dir / "clusters"

    with fasta_path.open("w") as file:
        for index, chain in enumerate(chains):
            file.write(f">{index}\n{chain}\n")

    subprocess.run(
        [
            executable,
            "-i", str(fasta_path),
            "-o", str(cluster_path),
            *CD_HIT_SETTINGS,
            "-T", "2",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    cluster_for_chain = {}
    cluster_id = None
    for line in cluster_path.with_suffix(".clstr").read_text().splitlines():
        if line.startswith(">Cluster"):
            cluster_id = int(line.split()[1])
        else:
            match = re.search(r">(\d+)\.\.\.", line)
            if match is None or cluster_id is None:
                raise ValueError(f"Unexpected CD-HIT output: {line}")
            chain = chains[int(match.group(1))]
            cluster_for_chain[chain] = cluster_id

    if len(cluster_for_chain) != len(chains):
        raise ValueError("CD-HIT did not assign every heavy chain a cluster.")
    return cluster_for_chain


def cd_hit_matches(reference, candidates, work_dir, executable):
    """Find chains that CD-HIT-2D assigns to a single reference chain."""
    chains = sorted(set(candidates) - {reference})
    matches = {reference}
    if not chains:
        return matches

    reference_path = work_dir / "reference.fa"
    query_path = work_dir / "queries.fa"
    output_path = work_dir / "unmatched.fa"
    reference_path.write_text(f">reference\n{reference}\n", encoding="ascii")
    with query_path.open("w", encoding="ascii") as file:
        for index, chain in enumerate(chains):
            file.write(f">{index}\n{chain}\n")

    # Allow a query to be longer than the reference. Coverage still applies to both.
    subprocess.run(
        [
            executable, "-i", str(reference_path), "-i2", str(query_path),
            "-o", str(output_path), *CD_HIT_SETTINGS, "-T", "1", "-s2", "0", "-S2", "999999",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    clusters_path = output_path.with_suffix(".fa.clstr")
    for match in re.finditer(r">(\d+)\.\.\.", clusters_path.read_text()):
        matches.add(chains[int(match.group(1))])
    return matches


def cluster_paired_chains(records, work_dir, executable):
    """Assign each pair to the first representative it matches on both chains."""
    pairs = {(record.vh_sequence, record.vl_sequence) for record in records}
    pending = sorted(pairs, key=lambda pair: (-sum(map(len, pair)), pair))
    cluster_for_pair = {}
    cluster_id = 0
    while pending:
        representative = pending[0]
        heavy, light = representative
        heavy_matches = cd_hit_matches(heavy, (pair[0] for pair in pending), work_dir, executable)
        heavy_candidates = [pair for pair in pending if pair[0] in heavy_matches]
        light_matches = cd_hit_matches(
            light, (pair[1] for pair in heavy_candidates), work_dir, executable
        )
        for pair in heavy_candidates:
            if pair[1] in light_matches:
                cluster_for_pair[pair] = cluster_id
        pending = [pair for pair in pending if pair not in cluster_for_pair]
        cluster_id += 1
    return cluster_for_pair


def assignment_cost(current, change, totals, fraction):
    """Change in normalized squared error after adding or removing target counts."""
    return sum(
        ((current[prop] + count) / totals[prop] - fraction) ** 2
        - (current[prop] / totals[prop] - fraction) ** 2
        for prop, count in change.items()
    )


def assign_clusters(cluster_counts, fractions, seed):
    """Greedy target balancing followed by improving moves of whole clusters."""
    if len(cluster_counts) < len(fractions):
        raise ValueError("At least three clusters are needed for three splits.")

    clusters = list(cluster_counts)
    random.Random(seed).shuffle(clusters)
    clusters.sort(key=lambda cid: sum(cluster_counts[cid].values()), reverse=True)

    splits = [[] for _ in fractions]
    split_counts = [Counter() for _ in fractions]
    totals = Counter()
    for counts in cluster_counts.values():
        totals.update(counts)

    for position, cid in enumerate(clusters):
        empty = [i for i, split in enumerate(splits) if not split]
        eligible = empty if len(clusters) - position == len(empty) else range(len(splits))
        index = min(eligible, key=lambda i: assignment_cost(
            split_counts[i], cluster_counts[cid], totals, fractions[i]
        ))
        splits[index].append(cid)
        split_counts[index].update(cluster_counts[cid])

    # Move a cluster only when the complete objective improves; keep all splits populated.
    while True:
        best_move = None
        best_change = -1e-12
        for source, ids in enumerate(splits):
            if len(ids) == 1:
                continue
            for cid in ids:
                counts = cluster_counts[cid]
                removal = {prop: -count for prop, count in counts.items()}
                removal_cost = assignment_cost(
                    split_counts[source], removal, totals, fractions[source]
                )
                for destination in range(len(splits)):
                    if destination == source:
                        continue
                    change = removal_cost + assignment_cost(
                        split_counts[destination], counts, totals, fractions[destination]
                    )
                    if change < best_change:
                        best_change = change
                        best_move = source, destination, cid
        if best_move is None:
            return splits
        source, destination, cid = best_move
        splits[source].remove(cid)
        splits[destination].append(cid)
        split_counts[source].subtract(cluster_counts[cid])
        split_counts[destination].update(cluster_counts[cid])


def write_antibody_splits(records, cluster_for_key, output, fractions, seed, *, paired=False):
    groups = defaultdict(list)
    for record in records:
        key = (record.vh_sequence, record.vl_sequence) if paired else record.vh_sequence
        groups[cluster_for_key[key]].append(record)
    cluster_counts = {
        cid: Counter(record.property_name for record in rows) for cid, rows in groups.items()
    }
    property_clusters = Counter(prop for counts in cluster_counts.values() for prop in counts)
    print("Clusters containing each property:", dict(sorted(property_clusters.items())))
    splits = assign_clusters(cluster_counts, fractions, seed)
    split_counts = []
    for name, ids in zip(SPLIT_NAMES, splits):
        rows = [(*record, cid) for cid in ids for record in groups[cid]]
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        print(f"{name}: {len(rows)} antibody measurements")
        split_counts.append(Counter(record[3] for record in rows))

    for prop, count in sorted(property_clusters.items()):
        coverage = [counts[prop] for counts in split_counts]
        missing = [name for name, n in zip(SPLIT_NAMES, coverage) if not n]
        print(f"{prop}: {count} clusters; train/val/test rows = {coverage}")
        if missing:
            print(f"  WARNING: {prop} absent from {', '.join(missing)}.")
        if count < len(fractions):
            print(f"  WARNING: {prop} has too few clusters to cover every split.")
        singletons = [name for name, n in zip(SPLIT_NAMES, coverage) if n == 1]
        if singletons:
            print(f"  WARNING: {prop} has only one row in {', '.join(singletons)}; "
                  "correlation metrics cannot be computed.")


def clean_meltome(raw_dir, output):
    path = find_input(raw_dir, "splits.zip")
    output.mkdir()

    # Each file is a separate benchmark view with its own split labels
    with zipfile.ZipFile(path) as archive:
        for view in ("mixed_split", "human", "human_cell"):
            seen = set()
            with (output / f"{view}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("sequence", "target", "set", "validation"))

                for row in read_zipped_csv(archive, f"splits/{view}.csv"):
                    sequence = clean_sequence(row["sequence"])
                    target = parse_number(row["target"])
                    if not sequence or set(sequence) - AMINO_ACIDS or target is None:
                        continue

                    record = (sequence, target, row["set"], row["validation"])
                    if record not in seen:
                        writer.writerow(record)
                        seen.add(record)

            print(f"Meltome {view}: {len(seen)} protein measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, help="Output folder for the selected mode.")
    parser.add_argument("--cd-hit", default="cd-hit")
    parser.add_argument("--cd-hit-2d", help="Path to cd-hit-2d for paired-chain mode.")
    parser.add_argument(
        "--paired-only", action="store_true",
        help="Write only the paired-chain splits to data/processed/paired_chains by default.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fractions", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    args = parser.parse_args()

    if not all(x > 0 for x in args.fractions) or not math.isclose(sum(args.fractions), 1):
        parser.error("The three split fractions must be positive and sum to 1.")
    output_path = args.out
    if args.paired_only:
        executable = args.cd_hit_2d or str(Path(args.cd_hit).with_name("cd-hit-2d"))
        output_path = output_path or Path("data/processed/paired_chains")
        executable_option = "--cd-hit-2d"
    else:
        executable = args.cd_hit
        output_path = output_path or Path("data/processed")
        executable_option = "--cd-hit"
    if not shutil.which(executable):
        parser.error(f"Install CD-HIT or supply the executable path with {executable_option}.")
    if output_path.is_symlink() or (
        output_path.exists() and (not output_path.is_dir() or any(output_path.iterdir()))
    ):
        parser.error("Use --out to choose a new or empty directory for this run.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        work_dir = Path(temp)
        output = work_dir / "processed"
        output.mkdir()

        records = clean_antibodies(args.raw)
        if args.paired_only:
            records = [record for record in records if record.vl_sequence]
            print(f"Kept {len(records)} measurements with both chains.", flush=True)
            clusters = cluster_paired_chains(records, work_dir, executable)
        else:
            clusters = cluster_heavy_chains(records, work_dir, executable)

        write_antibody_splits(
            records, clusters, output, args.fractions, args.seed, paired=args.paired_only
        )
        if not args.paired_only:
            clean_meltome(args.raw, output / "general_proteins")

        # Publish output only after every input has been processed.
        output.replace(output_path)


if __name__ == "__main__":
    main()
