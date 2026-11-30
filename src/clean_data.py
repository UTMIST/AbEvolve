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
from pathlib import Path


COLUMNS = (
    "antibody_name",
    "heavy_chain_seq",
    "light_chain_seq",
    "property_name",
    "experimental_value",
    "assay_unit",
)

GDP_ASSAYS = {
    "Titer": "µg/mL",
    "Tonset": "°C",
    "Tm1": "°C",
    "Tm2": "°C",
}

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYXBZJUO")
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
        with io.TextIOWrapper(
            binary_file, encoding="utf-8-sig", newline=""
        ) as text_file:
            yield from csv.DictReader(text_file)


def parse_number(value):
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
                    f"GDPa1/{assay}",
                    row[assay],
                    unit,
                )


def flab_unit(column, row):
    if any(marker in column for marker in ("(°C)", "(C)", "(oC)")):
        return "°C"
    if column in {"Expression [ER]", "enrichment ratio"}:
        return "ratio"
    if column == "Expression (µg/mL)":
        return "µg/mL"
    if column == "HEK Titer (mg/L)":
        return "mg/L"
    return row.get("Units") or "unreported"


def read_flab(raw_dir):
    path = find_input(raw_dir, "FLAb-main.zip")
    metadata = {
        "heavy", "light", "fitness", "Antibody", "HC_mut", "LC_mut",
        "Design", "format", "Units", "Assay/Protocol", "Origin", "Tm Type",
    }

    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            source = Path(member)
            if source.suffix != ".csv" or source.parent.parent.name != "data":
                continue
            if source.parent.name not in {"expression", "thermostability"}:
                continue

            for row in read_zipped_csv(archive, member):
                assay_columns = set(row) - metadata
                if len(assay_columns) != 1:
                    raise ValueError(f"Check the assay columns in {member}")

                column = assay_columns.pop()
                if column.startswith("DLS"):
                    continue  # This measures polydispersity

                # Preserve the study and assay so different measurements
                # remain distinguishable after merging the files.
                property_name = "/".join(filter(None, (
                    "FLAb", source.stem, column,
                    row.get("Tm Type"), row.get("Assay/Protocol"),
                )))

                yield (
                    row.get("Antibody", ""),
                    row["heavy"],
                    row.get("light", ""),
                    property_name,
                    row[column],
                    flab_unit(column, row),
                )


def clean_antibodies(raw_dir):
    records = set()
    counts = Counter()

    for reader in (read_gdpa1, read_flab):
        for name, heavy, light, prop, raw_value, unit in reader(raw_dir):
            heavy = clean_sequence(heavy)
            light = clean_sequence(light)
            value = parse_number(raw_value)

            if value is None or not heavy or set(heavy + light) - AMINO_ACIDS:
                counts["invalid or missing"] += 1
                continue

            name = name.strip()
            if not name:
                # Give unnamed sequences a reproducible ID.
                digest = hashlib.sha256(f"{heavy}|{light}".encode()).hexdigest()
                name = f"seq_{digest[:16]}"

            record = (name, heavy, light, prop, value, unit)
            if record in records:
                counts["duplicate"] += 1
            records.add(record)

    print(f"Retained {len(records)} antibody measurements.")
    print("Removed:", dict(counts))
    return sorted(records)


def cluster_heavy_chains(records, work_dir, executable):
    chains = sorted({record[1] for record in records})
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
    pairs = {record[1:3] for record in records}
    ordered_pairs = sorted(pairs, key=lambda pair: (-sum(map(len, pair)), pair))
    pending = dict.fromkeys(ordered_pairs)
    cluster_for_pair = {}
    while pending:
        representative = next(iter(pending))
        heavy, light = representative
        heavy_matches = cd_hit_matches(heavy, (pair[0] for pair in pending), work_dir, executable)
        heavy_candidates = [pair for pair in pending if pair[0] in heavy_matches]
        light_matches = cd_hit_matches(
            light, (pair[1] for pair in heavy_candidates), work_dir, executable
        )
        for pair in heavy_candidates:
            if pair[1] in light_matches:
                cluster_for_pair[pair] = representative
                del pending[pair]
    return cluster_for_pair


def write_antibody_splits(records, cluster_for_key, key, output, fractions, seed, *, paired=False):
    groups = defaultdict(list)
    for record in records:
        groups[cluster_for_key[key(record)]].append(record)

    if len(groups) < 3:
        raise ValueError("At least three clusters are needed for three splits.")

    # Shuffle first so equal-sized clusters have a reproducible tie-break.
    clusters = list(groups.values())
    random.Random(seed).shuffle(clusters)
    clusters.sort(key=len, reverse=True)

    splits = [[], [], []]
    targets = [fraction * len(records) for fraction in fractions]

    for position, cluster in enumerate(clusters):
        eligible = range(len(splits))
        if paired:
            empty = [i for i in eligible if not splits[i]]
            if len(clusters) - position == len(empty):
                eligible = empty
        index = max(eligible, key=lambda i: targets[i] - len(splits[i]))
        splits[index].extend(cluster)

    for name, rows in zip(SPLIT_NAMES, splits):
        with (output / f"{name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        print(f"{name}: {len(rows)} antibody measurements")


def clean_meltome(raw_dir, output):
    path = find_input(raw_dir, "splits.zip")
    output.mkdir()

    # Each file is a separate benchmark view with its own split labels
    with zipfile.ZipFile(path) as archive:
        for view in ("mixed_split", "human", "human_cell"):
            seen = set()
            with (output / f"{view}.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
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
            paired_records = [record for record in records if record[2]]
            print(f"Kept {len(paired_records)} measurements with both chains.", flush=True)
            clusters = cluster_paired_chains(paired_records, work_dir, executable)
            write_antibody_splits(
                paired_records, clusters, lambda record: record[1:3],
                output, args.fractions, args.seed, paired=True,
            )
        else:
            clusters = cluster_heavy_chains(records, work_dir, executable)
            write_antibody_splits(
                records, clusters, lambda record: record[1], output, args.fractions, args.seed
            )
            clean_meltome(args.raw, output / "general_proteins")

        # Publish output only after every input has been processed.
        output.replace(output_path)


if __name__ == "__main__":
    main()
