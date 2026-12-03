# data/

Raw and processed datasets. Gitignored — do not commit data files.

Antibody `train.csv`, `val.csv`, and `test.csv` files use:

```text
antibody_name, vh_sequence, vl_sequence, property_name, experimental_value,
assay_unit, source_dataset, assay_name, cluster_id
```

`property_name` identifies the endpoint: `Tm1`, `Tm2`, `Tonset`, `Tm`, `Fab_Tm`,
`Titer`, or `Expression_ER`. `assay_name` retains the original study/protocol
details; compare measurements using their assay and units.

`cluster_id` is added after clustering and shared by all measurements in that
sequence cluster. Each cluster belongs to one split. IDs are specific to the
clustering run and mode (heavy-only or paired-chain); CV folds can be assigned
separately later.

Assignment balances endpoint counts, then moves whole clusters when that reduces
the same error. Every split keeps at least one cluster. The cleaner prints
cluster counts and train/val/test row counts per property, with warnings about
missing properties or single-row subsets. These constraints do not guarantee
80/10/10 proportions or enough observations for each model.

See the [ingestion audit](../docs/data/ingestion_audit.md) for recoverable FLAb
records and additional GDPa1 assay data.

See [docs/data](../docs/data/formats.md) for format recommendations, Parquet usage, and how to add a custom dataset to the pipeline.
