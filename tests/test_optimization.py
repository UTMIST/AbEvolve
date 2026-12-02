import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize

from src.optimization.pareto_loop import (
    AMINO_ACIDS,
    AntibodyOptimizationProblem,
    AntibodyPointMutation,
    MockDevelopabilityScorer,
    MutationOnlyCrossover,
    WildTypeSampling,
    decode_batch,
    decode_seq,
    encode_seq,
)

WT_SEQ = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSA"


def test_encode_decode_roundtrip():
    vec = encode_seq(AMINO_ACIDS)
    assert vec.shape == (20,)
    assert vec.dtype == int
    assert decode_seq(vec) == AMINO_ACIDS


def test_mutation_respects_mask_and_edit_cap():
    np.random.seed(0)
    wt_vec = encode_seq(WT_SEQ)
    immutable_mask = np.zeros(len(WT_SEQ), dtype=bool)
    immutable_mask[:10] = True
    max_mutations = 5

    mutation = AntibodyPointMutation(
        wt_vec=wt_vec,
        immutable_mask=immutable_mask,
        max_mutations=max_mutations,
        max_edits_per_step=2,
    )

    X = np.tile(wt_vec, (25, 1))
    # Apply 15 successive rounds of mutation to stress-test the edit cap
    for _ in range(15):
        X = mutation._do(problem=None, X=X)

    for row in X:
        assert np.array_equal(row[:10], wt_vec[:10])
        assert int(np.sum(row != wt_vec)) <= max_mutations


def test_probabilistic_antifold_mutation():
    np.random.seed(1)
    wt_vec = encode_seq("AAAAA")  # index 0 for all positions
    immutable_mask = np.zeros(5, dtype=bool)

    # Put nearly all probability mass on 'C' (index 1)
    prob_matrix = np.full((5, 20), 1e-6)
    prob_matrix[:, 1] = 1.0

    mutation = AntibodyPointMutation(
        wt_vec=wt_vec,
        immutable_mask=immutable_mask,
        max_mutations=5,
        max_edits_per_step=1,
        prob_matrix=prob_matrix,
        temperature=0.5,
        top_k=3,
    )

    X = np.tile(wt_vec, (10, 1))
    mutated = mutation._do(problem=None, X=X)

    # Every edited position should have switched to 'C' (index 1)
    for row in mutated:
        diffs = row[row != wt_vec]
        assert len(diffs) == 1
        assert np.all(diffs == 1)


def test_pareto_loop_improves_hv_and_scores_are_fresh():
    wt_vec = encode_seq(WT_SEQ)
    immutable_mask = np.zeros(len(WT_SEQ), dtype=bool)
    immutable_mask[:5] = True
    max_mutations = 6

    scorer = MockDevelopabilityScorer(WT_SEQ)
    problem = AntibodyOptimizationProblem(WT_SEQ, scorer)
    algorithm = NSGA2(
        pop_size=20,
        sampling=WildTypeSampling(wt_vec, immutable_mask, init_edits=2),
        crossover=MutationOnlyCrossover(),
        mutation=AntibodyPointMutation(
            wt_vec=wt_vec,
            immutable_mask=immutable_mask,
            max_mutations=max_mutations,
            max_edits_per_step=2,
        ),
        eliminate_duplicates=True,
    )

    res = minimize(
        problem,
        algorithm,
        ("n_gen", 10),
        seed=42,
        save_history=True,
        verbose=False,
    )

    # 1. Hypervolume should grow across generations
    hv = HV(ref_point=np.array([-40.0, 1.5, 1.5]))
    hv_start = hv(res.history[0].opt.get("F"))
    hv_end = hv(res.history[-1].opt.get("F"))
    assert hv_end > hv_start

    # 2. All Pareto-optimal sequences must respect constraints
    for row in res.X:
        assert np.array_equal(row[:5], wt_vec[:5])
        assert int(np.sum(row != wt_vec)) <= max_mutations

    # 3. Regression check: returned scores must match freshly evaluated sequences
    raw = scorer.score(decode_batch(res.X))
    expected_f = np.column_stack([-raw[:, 0], raw[:, 1], -raw[:, 2]])
    np.testing.assert_allclose(res.F, expected_f)
