"""ipSAE: interface predicted aligned error, the score that decides a binder.

ipSAE turns the PAE matrix of a predicted complex into one number per chain
pair. Unlike ipTM it applies a PAE cutoff, so only residues that are actually
confidently placed *relative to the partner* contribute - which is why it
separates real interfaces from well-folded monomers far better than ipTM.

This is an independent implementation of the score defined by Dunbrack and
colleagues (IPSAE, https://github.com/DunbrackLab/IPSAE, bioRxiv 2025.02.10.637595).
The upstream script is a monolithic CLI; the semantics are reproduced here as a
small importable library so a pipeline can score thousands of designs.

Semantics that are easy to get wrong, and are reproduced deliberately:

* A residue pair counts only when its PAE is strictly below the cutoff
  (default 10 A). Nothing is clipped or weighted.
* Per source residue i the score is the mean of ptm(PAE[i, j], d0) over the
  valid partners j, divided by max(n_valid_i, 1) - so a residue with no valid
  partner contributes exactly 0 and can never win the maximum.
* The pair score is the maximum over source residues, not the mean. ipSAE is
  therefore a *best-residue* statistic: it asks "how confident is the model
  about the single best-placed residue of this chain relative to the other",
  which is what makes it robust for short binders.
* d0 comes in three flavours. d0chn uses the total residue count of the pair,
  d0dom the count of residues with at least one valid partner, and d0res - the
  official reported value - a per-residue count of valid partners.
* Upstream is internally inconsistent about small lengths: the scalar d0
  switches to the Yang-Skolnick formula only above L = 27, while the array
  version clamps L to a minimum of 26 and always applies the formula. The two
  therefore disagree for 26 < L <= 27 (e.g. L = 27: 1.000 vs 1.038). That is
  reproduced rather than "fixed", because a score that silently differs from
  the reference implementation is worse than a documented quirk. See
  :func:`calc_d0` and :func:`calc_d0_array`.

The distance cutoff of the upstream CLI does *not* enter the score; upstream
uses it only for interface bookkeeping. Neither does it here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PAE_CUTOFF = 10.0
VARIANTS = ("d0chn", "d0dom", "d0res")


def ptm(x: np.ndarray | float, d0: np.ndarray | float) -> np.ndarray | float:
    """The pTM kernel 1 / (1 + (x / d0)^2)."""
    return 1.0 / (1.0 + (np.asarray(x, dtype=np.float64) / d0) ** 2)


def calc_d0(length: float, min_value: float = 1.0) -> float:
    """Scalar d0, used for the chain-pair (d0chn) and domain (d0dom) variants.

    Follows upstream exactly: the Yang-Skolnick formula
    1.24 * (L - 15)^(1/3) - 1.8 applies only for L > 27, otherwise d0 is 1.0,
    and the result is floored at min_value. Note the consequence for
    26 < L <= 27, where this differs from :func:`calc_d0_array`.
    """
    n = float(length)
    if n > 27:
        d0 = 1.24 * (n - 15.0) ** (1.0 / 3.0) - 1.8
    else:
        d0 = 1.0
    return float(max(min_value, d0))


def calc_d0_array(length: np.ndarray | float, min_value: float = 1.0) -> np.ndarray:
    """Vectorised d0, used for the per-residue (d0res) variant.

    Follows upstream exactly: L is clamped to a minimum of 26, the formula is
    always applied, and the result is floored at min_value.
    """
    n = np.maximum(26.0, np.asarray(length, dtype=np.float64))
    return np.maximum(min_value, 1.24 * (n - 15.0) ** (1.0 / 3.0) - 1.8)


@dataclass(frozen=True)
class ChainPairScore:
    """ipSAE of one ordered chain pair (chain1 is the source side)."""

    chain1: str
    chain2: str
    n0chn: int
    n0dom: int
    d0chn: float
    d0dom: float
    ipsae_d0chn: float
    ipsae_d0chn_res: int
    ipsae_d0dom: float
    ipsae_d0dom_res: int
    ipsae_d0res: float
    ipsae_d0res_res: int
    n0res: int
    d0res: float

    def score(self, variant: str = "d0res") -> float:
        """Score of one variant; d0res is the official reported value."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        return float(getattr(self, f"ipsae_{variant}"))

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MaxScore:
    """Best ipSAE over every partner of one focus chain, in both directions.

    The n0*/d0* fields describe the direction that won, which is more useful
    than reporting the bookkeeping of the losing direction.
    """

    focus_chain: str
    partner: str
    variant: str
    ipsae_max: float
    ipsae_asym: float
    ipsae_asym_rev: float
    n0chn: int
    n0dom: int
    n0res: int
    d0chn: float
    d0dom: float
    d0res: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate(pae: np.ndarray, chains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pae_arr = np.asarray(pae, dtype=np.float64)
    chain_arr = np.asarray(chains)
    if pae_arr.ndim != 2 or pae_arr.shape[0] != pae_arr.shape[1]:
        raise ValueError(f"pae must be a square (N, N) matrix, got {pae_arr.shape}")
    if chain_arr.shape != (pae_arr.shape[0],):
        raise ValueError(
            f"chains must have one entry per residue: expected {(pae_arr.shape[0],)}, "
            f"got {chain_arr.shape}"
        )
    return pae_arr, chain_arr


def _pair_from_block(
    block: np.ndarray,
    idx_source: np.ndarray,
    n_partner: int,
    cutoff: float,
    chain1: str,
    chain2: str,
) -> ChainPairScore:
    """Score one source->partner PAE block. Shared by the pair and pooled paths."""
    valid = block < cutoff
    n0chn = int(len(idx_source) + n_partner)
    d0chn = calc_d0(n0chn)
    n0dom = int(valid.any(axis=1).sum() + valid.any(axis=0).sum())
    d0dom = calc_d0(n0dom)

    n0res = valid.sum(axis=1)
    d0res = calc_d0_array(n0res)
    denominator = np.maximum(n0res, 1)

    def by_residue(d0: np.ndarray | float) -> np.ndarray:
        transformed = ptm(block, d0) * valid
        return transformed.sum(axis=1) / denominator

    per_chn = by_residue(d0chn)
    per_dom = by_residue(d0dom)
    per_res = by_residue(d0res[:, None])

    best_chn = int(np.argmax(per_chn))
    best_dom = int(np.argmax(per_dom))
    best_res = int(np.argmax(per_res))

    return ChainPairScore(
        chain1=chain1,
        chain2=chain2,
        n0chn=n0chn,
        n0dom=n0dom,
        d0chn=d0chn,
        d0dom=d0dom,
        ipsae_d0chn=float(per_chn[best_chn]),
        ipsae_d0chn_res=int(idx_source[best_chn]),
        ipsae_d0dom=float(per_dom[best_dom]),
        ipsae_d0dom_res=int(idx_source[best_dom]),
        ipsae_d0res=float(per_res[best_res]),
        ipsae_d0res_res=int(idx_source[best_res]),
        n0res=int(n0res[best_res]),
        d0res=float(d0res[best_res]),
    )


def ipsae_chain_pair(
    pae: np.ndarray,
    chains: np.ndarray,
    chain1: str,
    chain2: str,
    cutoff: float = PAE_CUTOFF,
) -> ChainPairScore | None:
    """ipSAE of the ordered pair chain1 -> chain2.

    Returns None when either chain is absent from ``chains`` - an absent chain
    is a data problem the caller must handle, not a score of zero.
    """
    pae_arr, chain_arr = _validate(pae, chains)
    idx1 = np.flatnonzero(chain_arr == chain1)
    idx2 = np.flatnonzero(chain_arr == chain2)
    if len(idx1) == 0 or len(idx2) == 0:
        return None
    block = pae_arr[np.ix_(idx1, idx2)]
    return _pair_from_block(block, idx1, len(idx2), cutoff, chain1, chain2)


def ipsae_by_chain_pairs(
    pae: np.ndarray,
    chains: np.ndarray,
    cutoff: float = PAE_CUTOFF,
) -> dict[tuple[str, str], ChainPairScore]:
    """Every ordered pair of distinct chains, keyed (source, partner)."""
    pae_arr, chain_arr = _validate(pae, chains)
    names = sorted({str(c) for c in chain_arr})
    out: dict[tuple[str, str], ChainPairScore] = {}
    for c1 in names:
        for c2 in names:
            if c1 == c2:
                continue
            score = ipsae_chain_pair(pae_arr, chain_arr, c1, c2, cutoff=cutoff)
            if score is not None:
                out[(c1, c2)] = score
    return out


def ipsae_max_for_chain(
    pae: np.ndarray,
    chains: np.ndarray,
    focus_chain: str,
    cutoff: float = PAE_CUTOFF,
    variant: str = "d0res",
) -> MaxScore | None:
    """Best ipSAE for one chain over all partners and both directions.

    This is the number to rank binders by. For a multi-chain target the maximum
    over (A, binder), (B, binder), (C, binder) is what matters: pooling the
    target into one entity dilutes a design that binds a single chain, while a
    design that touches two chains scores well on both pairs.

    Returns None when the focus chain is absent or has no partner.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    pae_arr, chain_arr = _validate(pae, chains)
    if not np.any(chain_arr == focus_chain):
        return None
    partners = sorted({str(c) for c in chain_arr if str(c) != focus_chain})
    best: MaxScore | None = None
    for partner in partners:
        forward = ipsae_chain_pair(pae_arr, chain_arr, focus_chain, partner, cutoff=cutoff)
        reverse = ipsae_chain_pair(pae_arr, chain_arr, partner, focus_chain, cutoff=cutoff)
        if forward is None or reverse is None:
            continue
        f_val = forward.score(variant)
        r_val = reverse.score(variant)
        winner = forward if f_val >= r_val else reverse
        candidate = MaxScore(
            focus_chain=focus_chain,
            partner=partner,
            variant=variant,
            ipsae_max=max(f_val, r_val),
            ipsae_asym=f_val,
            ipsae_asym_rev=r_val,
            n0chn=winner.n0chn,
            n0dom=winner.n0dom,
            n0res=winner.n0res,
            d0chn=winner.d0chn,
            d0dom=winner.d0dom,
            d0res=winner.d0res,
        )
        if best is None or candidate.ipsae_max > best.ipsae_max:
            best = candidate
    return best


def ipsae_pooled(
    pae: np.ndarray,
    chains: np.ndarray,
    focus_chain: str,
    cutoff: float = PAE_CUTOFF,
) -> dict[str, float]:
    """Legacy pooled variant: every non-focus chain treated as one partner.

    This is the older mosaic / BoltzGen formulation. It is kept because published
    numbers are comparable only under this definition. Note that the reverse
    direction is computed on the transposed block, not on PAE[partner, focus]:
    for an asymmetric PAE matrix the two differ, and the difference is
    deliberate upstream behaviour rather than a bug.
    """
    pae_arr, chain_arr = _validate(pae, chains)
    idx_focus = np.flatnonzero(chain_arr == focus_chain)
    idx_other = np.flatnonzero(chain_arr != focus_chain)
    if len(idx_focus) == 0 or len(idx_other) == 0:
        return {}
    block = pae_arr[np.ix_(idx_focus, idx_other)]
    forward = _pair_from_block(block, idx_focus, len(idx_other), cutoff, focus_chain, "*")
    reverse = _pair_from_block(block.T, idx_other, len(idx_focus), cutoff, "*", focus_chain)
    return {
        "ipsae_pooled": forward.ipsae_d0res,
        "ipsae_pooled_rev": reverse.ipsae_d0res,
        "ipsae_pooled_max": max(forward.ipsae_d0res, reverse.ipsae_d0res),
    }
