# CrossAbSense: Inputs, Outputs, and Tensor Shapes

CrossAbSense uses separate property-specific models to predict antibody developability from paired heavy- and light-chain sequences.

| Property | Encoder(s) | Output unit |
|---|---|---|
| Thermostability (Tm2) | ESM-C 6B + ProtT5 | °C |
| Expression yield (Titer) | ESM-C 6B | µg/mL |

## 1. Inputs

Each input represents one antibody with the following fields:

| Field | Description |
|---|---|
| `antibody_id` | Antibody identifier |
| `vh_protein_sequence` | Heavy-chain variable domain |
| `vl_protein_sequence` | Light-chain variable domain |
| `hc_subtype` | IgG1, IgG2 or IgG4 |
| `lc_subtype` | Kappa or Lambda |

Both pretrained models operate on **mature full-chain sequences**. CrossAbSense reconstructs these from the variable domains and subtype-specific constant regions. Known full-chain sequences can alternatively be supplied directly.

For AbEvolve, subtype information must be recovered from source metadata when using variable-domain sequences.

## 2. Architecture

The protein language model encoders are frozen. Heavy and light chains are encoded separately, followed by learned projections, attention-based pooling, chain fusion and property prediction.

- **Tm2:** Concatenates residue-level ESM-C and ProtT5 embeddings.
- **Titer:** Uses ESM-C embeddings alongside 33 antibody-level descriptors.

The property-specific decoder is trained on experimental measurements.

## 3. Tensor Shapes

Let:

- `B` = batch size
- `T_H` = heavy-chain token length
- `T_L` = light-chain token length

Token lengths include special tokens and padding.

| Stage | Tm2 | Titer |
|---|---|---|
| Heavy-chain embedding | `(B, T_H, 3584)` | `(B, T_H, 2560)` |
| Light-chain embedding | `(B, T_L, 3584)` | `(B, T_L, 2560)` |
| Heavy-chain projection | `(B, T_H, 768)` | `(B, T_H, 1536)` |
| Light-chain projection | `(B, T_L, 768)` | `(B, T_L, 1536)` |
| Pooled heavy chain | `(B, 768)` | `(B, 1536)` |
| Pooled light chain | `(B, 768)` | `(B, 1536)` |
| Additional descriptors | None | `(B, 33)` |
| Decoder output | `(B, 1)` | `(B, 1)` |

For Tm2, ESM-C and ProtT5 embeddings are concatenated along the feature dimension:

`2560 + 1024 = 3584`

For Titer, the 33 additional descriptors include sequence, germline, CDR, humanness and canonical-structure features. Some descriptors currently use fallback values because their annotation dependencies are unavailable.

## 4. Outputs

Each model produces one scalar prediction per antibody.

| Output | Shape | Units |
|---|---|---|
| `Tm2_prediction` | `(B, 1)` | °C |
| `Titer_prediction` | `(B, 1)` | µg/mL |

The inference pipeline reverses the training target transformations, returning predictions on their original experimental scales.

## 5. Embedding Cache

Embeddings can be precomputed and reused during decoder training.

Each unique chain sequence is associated with a residue-level tensor:

| Encoder | Cached tensor shape |
|---|---|
| ESM-C 6B | `(T, 2560)` |
| ProtT5 | `(T, 1024)` |

Heavy and light chains are cached separately, without a batch dimension.

## 6. AbEvolve Integration

- Use CrossAbSense as a property-specific developability oracle.
- Preserve the distinction between variable-domain and full-chain embeddings.
- Use matching experimental endpoints (`Tm2` and `Titer`) for evaluation.
- Train property decoders using shared cluster-aware partitions for fair comparison against other architectures.
- Evaluate generalization using independent experimental data.

Released CrossAbSense checkpoints were trained on GDPa1; evaluating them on GDPa1 subsets does not constitute independent held-out evaluation. Use batch size 1 for pretrained inference until equivalence across batch sizes has been verified.