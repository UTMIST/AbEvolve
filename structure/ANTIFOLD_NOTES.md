# AntiFold Technical Notes

## 1. Overview

AntiFold is an inverse-folding model: it takes an antibody's 3D structure and predicts which amino acids are compatible with its structure.

For this test, AntiFold was run on the SAbDAb2 antibody structure `pdb_000012qa_H_L_ab_variable.pdb`, using heavy chain H and light chain L.

## 2. Input and tensor shapes

The input is a PDB file containing the antibody's 3D backbone structure.

Conceptually, the backbone coordinates can be represented as a tensor of shape:

- `[L, 3, 3]` for one structure
- `[B, L, 3, 3]` when batched

Where:
- `B` = number of structures in the batch
- `L` = number of residues
- The first `3` represents the backbone atoms N, CA, and C
- The second `3` represents their x, y, and z coordinates

AntiFold uses this structural information to predict amino-acid compatibility at each residue position.

## 3. Output 1: Overall structural compatibility score

The file `antifold_score.txt` stores AntiFold's `global_score` for the original antibody sequence.

- `global_score` summarizes the model's sequence–structure compatibility across the full antibody variable domain.
- Higher values indicate better predicted compatibility with the supplied backbone.
- It is a model score, **not** a percentage or an experimentally measured folding or stability probability.

## 4. Output 2: Amino-acid probability matrix

The file `antifold_probabilities.csv` contains a matrix of shape `[L, 20]`.

- Each row represents one residue position.
- Each of the 20 columns represents a standard amino acid, in the order `ACDEFGHIKLMNPQRSTVWY`.
- Each value represents the model's predicted probability for that amino acid at that position.

AntiFold's original CSV contains log-probability values. The test script converts these to probabilities using the exponential function and normalizes each row.

A higher probability means AntiFold considers that amino acid more compatible with the local structural context.

## 5. Using probabilities to filter mutations

The probability matrix can help identify mutations that are less compatible with the antibody's existing structure.

For a proposed mutation at position `i` from amino acid `a` to amino acid `b`, inspect the predicted probability of `b` at position `i`.

- **Higher probability:** The substitution is more compatible according to AntiFold.
- **Lower probability:** The substitution is less compatible and could be filtered out or flagged for further evaluation.

This provides a structural plausibility filter for candidate mutations in the developability-surrogate workflow (GitHub issue #4).

Importantly, AntiFold predictions do not establish whether a mutation improves expression, solubility, aggregation, binding, or experimental stability. Those properties require separate evaluation.