"""Acceptance tests for ipSAE.

The first block ports the invariants the reference workspace checks on its own
implementation; they are the properties that must hold for the score to mean
anything. The second block pins the d0 quirks and the cutoff semantics.
"""

from __future__ import annotations

import numpy as np
import pytest

from orthobinder.core.ipsae import (
    calc_d0,
    calc_d0_array,
    ipsae_by_chain_pairs,
    ipsae_chain_pair,
    ipsae_max_for_chain,
    ipsae_pooled,
    ptm,
)


def make_pae(n_a: int = 10, n_b: int = 8, intra: float = 2.0, cross: float = 5.0):
    """Two-chain PAE matrix with a constant intra-chain and cross-chain error."""
    n = n_a + n_b
    chains = np.array(["A"] * n_a + ["B"] * n_b)
    pae = np.full((n, n), cross, dtype=np.float64)
    pae[:n_a, :n_a] = intra
    pae[n_a:, n_a:] = intra
    return pae, chains


# --- invariants -----------------------------------------------------------


def test_perfect_cross_chain_pae_scores_one():
    pae, chains = make_pae(cross=0.0)
    score = ipsae_chain_pair(pae, chains, "A", "B")
    assert score is not None
    assert score.ipsae_d0res == pytest.approx(1.0, abs=1e-9)


def test_pae_above_cutoff_scores_zero():
    pae, chains = make_pae(cross=20.0)
    score = ipsae_chain_pair(pae, chains, "A", "B")
    assert score is not None
    assert score.ipsae_d0res == pytest.approx(0.0, abs=1e-12)
    assert score.n0dom == 0


def test_lowering_cross_pae_never_lowers_the_score():
    pae, chains = make_pae(cross=8.0)
    worse = ipsae_chain_pair(pae, chains, "A", "B")
    pae_low, _ = make_pae(cross=1.0)
    better = ipsae_chain_pair(pae_low, chains, "A", "B")
    assert worse is not None and better is not None
    assert better.ipsae_d0chn >= worse.ipsae_d0chn
    assert better.ipsae_d0res >= worse.ipsae_d0res


def test_scores_stay_in_the_unit_interval_for_both_directions():
    rng = np.random.default_rng(7)
    pae, chains = make_pae()
    pae = pae + rng.normal(scale=3.0, size=pae.shape)
    pae = np.abs(pae)
    forward = ipsae_chain_pair(pae, chains, "A", "B")
    reverse = ipsae_chain_pair(pae, chains, "B", "A")
    assert forward is not None and reverse is not None
    for score in (forward, reverse):
        for variant in ("d0chn", "d0dom", "d0res"):
            assert 0.0 <= score.score(variant) <= 1.0


def test_max_is_the_larger_of_the_two_directions():
    rng = np.random.default_rng(11)
    pae, chains = make_pae()
    pae = np.abs(pae + rng.normal(scale=4.0, size=pae.shape))
    # ipsae_asym is the focus->partner direction, ipsae_asym_rev the reverse.
    forward = ipsae_chain_pair(pae, chains, "B", "A")
    reverse = ipsae_chain_pair(pae, chains, "A", "B")
    best = ipsae_max_for_chain(pae, chains, "B")
    assert forward is not None and reverse is not None and best is not None
    assert best.ipsae_max == pytest.approx(max(forward.ipsae_d0res, reverse.ipsae_d0res))
    assert best.ipsae_asym == pytest.approx(forward.ipsae_d0res)
    assert best.ipsae_asym_rev == pytest.approx(reverse.ipsae_d0res)


def test_symmetric_pae_gives_equal_directions():
    pae, chains = make_pae(cross=6.0)
    pae = (pae + pae.T) / 2.0
    forward = ipsae_chain_pair(pae, chains, "A", "B")
    reverse = ipsae_chain_pair(pae, chains, "B", "A")
    assert forward is not None and reverse is not None
    assert forward.ipsae_d0res == pytest.approx(reverse.ipsae_d0res)


def test_absent_chain_returns_none_instead_of_a_number():
    pae, chains = make_pae()
    assert ipsae_chain_pair(pae, chains, "A", "Z") is None
    assert ipsae_max_for_chain(pae, chains, "Z") is None
    assert ipsae_pooled(pae, chains, "Z") == {}


def test_every_ordered_pair_is_reported():
    pae, chains = make_pae()
    pairs = ipsae_by_chain_pairs(pae, chains)
    assert set(pairs) == {("A", "B"), ("B", "A")}


# --- d0 and cutoff semantics ---------------------------------------------


def test_scalar_d0_switches_only_above_27():
    assert calc_d0(10) == pytest.approx(1.0)
    assert calc_d0(27) == pytest.approx(1.0)
    assert calc_d0(28) == pytest.approx(1.24 * (28 - 15) ** (1 / 3) - 1.8)


def test_array_d0_clamps_to_26_and_differs_from_scalar_at_27():
    assert calc_d0_array(10) == pytest.approx(1.0)
    assert calc_d0_array(26) == pytest.approx(1.0)
    # The documented upstream inconsistency: 27 gives 1.038 here, 1.000 above.
    assert calc_d0_array(27) == pytest.approx(1.24 * 12 ** (1 / 3) - 1.8)
    assert calc_d0_array(27) != pytest.approx(calc_d0(27))


def test_ptm_kernel():
    assert ptm(0.0, 1.0) == pytest.approx(1.0)
    assert ptm(1.0, 1.0) == pytest.approx(0.5)
    assert ptm(np.array([0.0, 1.0]), 1.0) == pytest.approx([1.0, 0.5])


def test_cutoff_is_strict():
    pae, chains = make_pae(cross=10.0)
    at_cutoff = ipsae_chain_pair(pae, chains, "A", "B")
    assert at_cutoff is not None
    assert at_cutoff.n0dom == 0  # 10.0 is not < 10.0
    pae[:10, 10:] = 9.999
    below = ipsae_chain_pair(pae, chains, "A", "B")
    assert below is not None
    assert below.n0dom > 0


def test_best_residue_is_reported_as_a_global_index():
    pae, chains = make_pae(n_a=5, n_b=5, cross=9.0)
    # Make one source residue of chain A confidently placed against chain B.
    pae[3, 5:] = 0.5
    score = ipsae_chain_pair(pae, chains, "A", "B")
    assert score is not None
    assert score.ipsae_d0res_res == 3
    assert score.n0res == 5


def test_pooled_matches_pair_for_two_chains():
    pae, chains = make_pae(cross=4.0)
    pae = (pae + pae.T) / 2.0
    pooled = ipsae_pooled(pae, chains, "B")
    pair = ipsae_chain_pair(pae, chains, "B", "A")
    assert pair is not None
    assert pooled["ipsae_pooled"] == pytest.approx(pair.ipsae_d0res)


def test_multi_chain_target_takes_the_best_partner():
    n_a, n_b, n_c = 6, 6, 6
    chains = np.array(["A"] * n_a + ["B"] * n_b + ["C"] * n_c + ["X"] * 4)
    n = len(chains)
    pae = np.full((n, n), 15.0)
    # The binder X is well placed against chain C only. PAE must be small
    # relative to d0 (which floors at 1.0 for a 6-residue interface) to score high.
    pae[n_a + n_b : n_a + n_b + n_c, n_a + n_b + n_c :] = 0.1
    pae[n_a + n_b + n_c :, n_a + n_b : n_a + n_b + n_c] = 0.1
    best = ipsae_max_for_chain(pae, chains, "X")
    assert best is not None
    assert best.partner == "C"
    assert best.ipsae_max > 0.9


def test_input_shape_is_validated():
    pae, chains = make_pae()
    with pytest.raises(ValueError):
        ipsae_chain_pair(pae[:, :-1], chains, "A", "B")
    with pytest.raises(ValueError):
        ipsae_chain_pair(pae, chains[:-1], "A", "B")


def test_unknown_variant_is_rejected():
    pae, chains = make_pae()
    with pytest.raises(ValueError):
        ipsae_max_for_chain(pae, chains, "A", variant="d0nope")
