import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize

# ---------------------------------------------------------------------------
# 1. Sequence Encoding / Decoding
# ---------------------------------------------------------------------------
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}


def encode_seq(seq: str) -> np.ndarray:
    return np.array([AA_TO_IDX[aa] for aa in seq], dtype=int)


def decode_seq(vec: np.ndarray) -> str:
    return "".join(IDX_TO_AA[int(i)] for i in vec)


def decode_batch(X: np.ndarray) -> list[str]:
    return [decode_seq(row) for row in X]


# ---------------------------------------------------------------------------
# 2. Pluggable Scorer Interface (Mock)
# ---------------------------------------------------------------------------
class MockDevelopabilityScorer:
    """
    Swap this class out later for real ESM + MLP predictors and AntiFold.
    Contract: score(sequences) -> np.ndarray of shape (N, 3)
      col 0: thermostability (higher is better, e.g. Tm in °C)
      col 1: aggregation risk (lower is better, 0 to 1)
      col 2: structural compatibility (higher is better, e.g. log-likelihood)
    """

    def __init__(self, wt_seq: str):
        self.wt_seq = wt_seq
        self.stable_aas = set("VILFWYRK")   # proxy: boosts mock Tm
        self.sticky_aas = set("VILFWY")     # proxy: increases mock aggregation

    def score(self, sequences: list[str]) -> np.ndarray:
        scores = np.zeros((len(sequences), 3), dtype=float)
        seq_len = len(self.wt_seq)

        for i, seq in enumerate(sequences):
            # Objective 1: Thermostability (higher = better)
            tm = 55.0 + 35.0 * \
                (sum(aa in self.stable_aas for aa in seq) / seq_len)

            # Objective 2: Aggregation risk (lower = better)
            agg = sum(aa in self.sticky_aas for aa in seq) / seq_len

            # Objective 3: Structural compatibility (higher = better; penalize drift)
            mismatches = sum(a != b for a, b in zip(seq, self.wt_seq))
            struct = -mismatches / seq_len

            scores[i] = [tm, agg, struct]

        return scores


# ---------------------------------------------------------------------------
# 3. Custom pymoo Problem
# ---------------------------------------------------------------------------
class AntibodyOptimizationProblem(Problem):
    def __init__(self, wt_seq: str, scorer: MockDevelopabilityScorer):
        self.wt_seq = wt_seq
        self.scorer = scorer
        super().__init__(
            n_var=len(wt_seq),
            n_obj=3,
            xl=0,
            xu=19,
            vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        sequences = decode_batch(X)
        raw = self.scorer.score(sequences)

        # pymoo minimizes all objectives -> negate metrics we want to maximize
        F = np.column_stack([
            -raw[:, 0],   # maximize thermostability
            raw[:, 1],    # minimize aggregation risk
            -raw[:, 2],   # maximize structural compatibility
        ])
        out["F"] = F


# ---------------------------------------------------------------------------
# 4. Initial Population Sampling (Wild-Type + Small Perturbations)
# ---------------------------------------------------------------------------
class WildTypeSampling(Sampling):
    def __init__(self, wt_vec: np.ndarray, immutable_mask: np.ndarray, init_edits: int = 2):
        super().__init__()
        self.wt_vec = wt_vec
        self.immutable_mask = immutable_mask
        self.init_edits = init_edits

    def _do(self, problem, n_samples, **kwargs):
        X = np.tile(self.wt_vec, (n_samples, 1))
        mutable_idx = np.where(~self.immutable_mask)[0]

        # Keep index 0 as exact wild-type; perturb the rest by 1..init_edits
        for i in range(1, n_samples):
            n_edits = np.random.randint(1, self.init_edits + 1)
            positions = np.random.choice(mutable_idx, size=min(
                n_edits, len(mutable_idx)), replace=False)
            for pos in positions:
                choices = [a for a in range(20) if a != X[i, pos]]
                X[i, pos] = np.random.choice(choices)
        return X


# ---------------------------------------------------------------------------
# 5. Custom Point Mutation Operator (AntiFold-Ready)
# ---------------------------------------------------------------------------
class MutationOnlyCrossover(Crossover):
    """Pass-through operator that forces pymoo to create fresh unevaluated offspring."""

    def __init__(self):
        super().__init__(n_parents=1, n_offsprings=1)

    def _do(self, problem, X, **kwargs):
        return X.copy()


class AntibodyPointMutation(Mutation):
    def __init__(
        self,
        wt_vec: np.ndarray,
        immutable_mask: np.ndarray,
        max_mutations: int = 8,
        max_edits_per_step: int = 2,
        prob_matrix: np.ndarray | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
    ):
        super().__init__()
        self.wt_vec = wt_vec
        self.immutable_mask = immutable_mask
        self.max_mutations = max_mutations
        self.max_edits_per_step = max_edits_per_step
        self.prob_matrix = prob_matrix  # shape (seq_len, 20) from AntiFold
        self.temperature = temperature
        self.top_k = top_k

    def _sample_aa(self, pos: int, current_aa: int) -> int:
        if self.prob_matrix is None:
            choices = [a for a in range(20) if a != current_aa]
            return int(np.random.choice(choices))

        # AntiFold-guided sampling with temperature scaling and optional top-k
        probs = np.clip(self.prob_matrix[pos].astype(float), 1e-12, 1.0)
        logits = np.log(probs) / self.temperature
        logits[current_aa] = -np.inf  # guarantee an actual mutation

        if self.top_k is not None and self.top_k < 19:
            cutoff = np.partition(logits, -self.top_k)[-self.top_k]
            logits[logits < cutoff] = -np.inf

        shifted = logits - np.max(logits)
        weights = np.exp(shifted)
        weights /= weights.sum()
        return int(np.random.choice(20, p=weights))

    def _do(self, problem, X, **kwargs):
        Xp = X.copy()
        mutable_mask = ~self.immutable_mask

        for i in range(len(Xp)):
            n_edits = np.random.randint(1, self.max_edits_per_step + 1)
            for _ in range(n_edits):
                mutated_mask = Xp[i] != self.wt_vec
                dist = int(mutated_mask.sum())

                # If at wild-type edit cap, only modify already-mutated sites
                if dist >= self.max_mutations:
                    valid_positions = np.where(mutated_mask & mutable_mask)[0]
                else:
                    valid_positions = np.where(mutable_mask)[0]

                if len(valid_positions) == 0:
                    break

                pos = int(np.random.choice(valid_positions))
                Xp[i, pos] = self._sample_aa(pos, int(Xp[i, pos]))

        return Xp


# ---------------------------------------------------------------------------
# 6. Run the Evolutionary Loop & Track Hypervolume
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example short antibody heavy-chain fragment
    wt_seq = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISR"
    wt_vec = encode_seq(wt_seq)

    # Example: lock first 5 residues (replace later with CDR/conserved-residue mask)
    immutable_mask = np.zeros(len(wt_seq), dtype=bool)
    immutable_mask[:5] = True

    scorer = MockDevelopabilityScorer(wt_seq)
    problem = AntibodyOptimizationProblem(wt_seq, scorer)

    algorithm = NSGA2(
        pop_size=40,
        sampling=WildTypeSampling(wt_vec, immutable_mask, init_edits=2),
        crossover=MutationOnlyCrossover(),
        mutation=AntibodyPointMutation(
            wt_vec=wt_vec,
            immutable_mask=immutable_mask,
            max_mutations=8,
            max_edits_per_step=2,
        ),
        eliminate_duplicates=True,
    )

    res = minimize(
        problem,
        algorithm,
        ("n_gen", 20),
        seed=42,
        save_history=True,
        verbose=False,
    )

    # Track hypervolume across generations (ref_point must be worse than all F values)
    ref_point = np.array([-40.0, 1.5, 1.5])
    hv = HV(ref_point=ref_point)
    hv_history = [hv(gen.opt.get("F")) for gen in res.history]

    print(f"Gen 1 HV:  {hv_history[0]:.4f}")
    print(f"Gen 20 HV: {hv_history[-1]:.4f}")
    print(f"Final Pareto front size: {len(res.X)}\n")

    header = (
        f"{'Edits':>5} | {'Tm (°C)':>8} | {'Agg Risk':>8} | "
        f"{'Struct':>8} | Sequence (first 25 aa)"
    )
    print(header)
    print("-" * 68)
    for x, f in zip(res.X, res.F):
        edits = int(np.sum(x != wt_vec))
        tm, agg, struct = -f[0], f[1], -f[2]
        print(
            f"{edits:5d} | {tm:8.2f} | {agg:8.3f} | {struct:8.3f} | {decode_seq(x)[:25]}...")
