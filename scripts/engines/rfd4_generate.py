#!/usr/bin/env python
"""Launch wrapper for RFD4-Proteina on a host that cannot install its torch.

Upstream asks for torch >= 2.11, whose wheels are manylinux_2_28 only. On a
CentOS 7 host with glibc 2.17 the newest usable torch is 2.6, and four API
differences stand between that and a working generator. This wrapper installs
them before importing the real entry point:

1. ``torch.fx.experimental.symbolic_shapes.has_static_value`` - only called by
   the optional cuEq fast path, which is not installed; an equivalent
   implementation is enough.
2. ``torch.optim.Muon`` - needs torch >= 2.9. Inference never instantiates it,
   so a stub that refuses to be constructed is honest.
3. ``atomworks.io.utils.io_utils.to_cif_string`` - missing in the installed
   atomworks; reimplemented on top of ``to_cif_file``.
4. biotite 2.0 moved ``connect_via_residue_names`` to module level and made
   ``superimpose`` return only the transform; the generator still uses the 1.x
   shapes.

Two further adjustments keep torch 2.6 happy: ``torch.compile`` is forced to
``fullgraph=False`` (dynamo cannot type ``tuple[Linear, ...]``) and lightning's
``apply_to_collection`` is stopped from exploding ``AtomArrayPlus``, which is a
Sequence and would otherwise be rebuilt as a per-atom list.

Usage::

    python scripts/engines/rfd4_generate.py inputs=spec.yaml out_dir=... \\
        num_replicates=1 batch_size=1 seed=1 hf_ckpt_revision=null '~metrics'

Pass this file to the adapter with
``--set generate_script=/path/to/scripts/engines/rfd4_generate.py``.
"""

from __future__ import annotations

import sys

import torch
from torch.fx.experimental import symbolic_shapes

if not hasattr(symbolic_shapes, "has_static_value"):

    def has_static_value(value, *args, **kwargs):
        return isinstance(value, int) and not isinstance(value, bool)

    symbolic_shapes.has_static_value = has_static_value
    print("[shim] torch.fx.experimental.symbolic_shapes.has_static_value", file=sys.stderr)

if not hasattr(torch.optim, "Muon"):

    class _MuonStub(torch.optim.Optimizer):
        """Placeholder for an optimiser this environment never uses."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch.optim.Muon needs torch>=2.9; inference only here")

        def step(self, closure=None):  # pragma: no cover
            raise RuntimeError("not implemented")

    torch.optim.Muon = _MuonStub
    print("[shim] torch.optim.Muon (stub, inference only)", file=sys.stderr)

import atomworks.io.utils.io_utils as _aw_io  # noqa: E402

try:
    import torch._dynamo as _dynamo

    _dynamo.config.suppress_errors = True
except Exception:  # pragma: no cover - dynamo is optional
    pass

_original_compile = torch.compile


def _compile(fn=None, **kwargs):
    """torch.compile that never asks dynamo for a whole graph."""
    kwargs["fullgraph"] = False
    if fn is None:
        return lambda f: _original_compile(f, **kwargs)
    return _original_compile(fn, **kwargs)


torch.compile = _compile

if not hasattr(_aw_io, "to_cif_string"):

    def _to_cif_string(structure, dest=None, *, config=None, **kwargs):
        return _aw_io.to_cif_file(structure, None, file_type="cif", config=config)

    _aw_io.to_cif_string = _to_cif_string
    print("[shim] atomworks.io.utils.io_utils.to_cif_string", file=sys.stderr)

import biotite.structure as _bs  # noqa: E402
import lightning_utilities.core.apply_func as _lu_apply  # noqa: E402
from atomworks.io.utils.atom_array_plus import AtomArrayPlus  # noqa: E402

if not hasattr(_bs.BondList, "connect_via_residue_names"):

    def _connect_via_residue_names(self, atoms, inter_residue=True, **kwargs):
        return _bs.connect_via_residue_names(atoms, inter_residue=inter_residue)

    _bs.BondList.connect_via_residue_names = _connect_via_residue_names
    print("[shim] BondList.connect_via_residue_names", file=sys.stderr)

if not hasattr(_bs.bonds, "connect_via_residue_names"):
    _bs.bonds.connect_via_residue_names = _bs.connect_via_residue_names
    print("[shim] biotite.structure.bonds.connect_via_residue_names", file=sys.stderr)

_original_superimpose = _bs.superimpose


def _superimpose(fixed, mobile, atom_mask=None, **kwargs):
    """Restore the biotite 1.x signature: (aligned coordinates, transform)."""
    transform = _original_superimpose(
        fixed=fixed, mobile=mobile, atom_mask=atom_mask, **kwargs
    )
    coords = mobile.coord if hasattr(mobile, "coord") else mobile
    return transform.apply(coords), transform


_bs.superimpose = _superimpose
import biotite.structure.atoms as _bsa  # noqa: E402

_bsa.superimpose = _superimpose
print("[shim] superimpose restored to (aligned_coords, transform)", file=sys.stderr)

_original_slow = _lu_apply._apply_to_collection_slow


def _patched_slow(data, *args, **kwargs):
    if isinstance(data, AtomArrayPlus):
        return data
    return _original_slow(data, *args, **kwargs)


_lu_apply._apply_to_collection_slow = _patched_slow
print("[shim] apply_to_collection leaves AtomArrayPlus intact", file=sys.stderr)

from script_utils.entrypoints import generate  # noqa: E402

if __name__ == "__main__":
    generate()
