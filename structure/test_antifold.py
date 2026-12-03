import csv
import math
import re
import subprocess
from pathlib import Path


# Paths
REPO_DIR = Path(__file__).resolve().parents[1]
ANTIFOLD_DIR = REPO_DIR.parent / "AntiFold"

PYTHON = ANTIFOLD_DIR / ".venv" / "Scripts" / "python.exe"

PDB_FILE = (
    ANTIFOLD_DIR
    / "data" / "sabdab2" / "variable"
    / "pdb_000012qa_H_L_ab_variable.pdb"
)

OUTPUT_DIR = ANTIFOLD_DIR / "output" / "abevolve_test"

# The 20 standard amino acids
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def main():
    # 1. Run AntiFold inference
    command = [
        str(PYTHON),
        "antifold/main.py",
        "--pdb_file", str(PDB_FILE),
        "--heavy_chain", "H",
        "--light_chain", "L",
        "--out_dir", str(OUTPUT_DIR),
        "--num_seq_per_target", "1",
        "--sampling_temp", "1.0",
        "--regions", "CDRH3",
        "--device", "cpu",
        "--seed", "42",
    ]

    subprocess.run(command, cwd=ANTIFOLD_DIR, check=True)

    # 2. Locate AntiFold outputs
    csv_file = next(OUTPUT_DIR.glob("*.csv"))
    fasta_file = next(OUTPUT_DIR.glob("*.fasta"))

    # 3. Extract overall compatibility score
    with fasta_file.open(encoding="utf-8") as file:
        original_header = next(
            line.strip() for line in file if line.startswith(">")
        )

    match = re.search(
        r"global_score=([-+]?\d*\.?\d+)",
        original_header,
    )

    if not match:
        raise ValueError("Could not find global_score in FASTA.")

    score = float(match.group(1))

    score_file = REPO_DIR / "structure" / "antifold_score.txt"
    score_file.write_text(
        f"Global structural compatibility score: {score}\n",
        encoding="utf-8",
    )

    # 4. Extract and convert amino-acid log probabilities
    probability_rows = []

    with csv_file.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            probabilities = [
                math.exp(float(row[aa]))
                for aa in AMINO_ACIDS
            ]

            # Normalize to account for CSV rounding.
            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            probability_rows.append(probabilities)

    if not probability_rows:
        raise ValueError("No probability rows found.")

    # 5. Save the probability matrix
    probability_file = (
        REPO_DIR / "structure" / "antifold_probabilities.csv"
    )

    with probability_file.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(AMINO_ACIDS)
        writer.writerows(probability_rows)

    # 6. Print both outputs
    print("\nOVERALL STRUCTURAL COMPATIBILITY SCORE")
    print(f"global_score = {score}")

    print("\nAMINO-ACID PROBABILITY TABLE")
    print(f"Shape: ({len(probability_rows)}, 20)")
    print(",".join(AMINO_ACIDS))

    for row in probability_rows:
        print(",".join(f"{p:.6f}" for p in row))

    print("\nSaved:")
    print(score_file)
    print(probability_file)


if __name__ == "__main__":
    main()