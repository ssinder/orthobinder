"""The engine registry: names in, adapters out.

Two things live here.  The first is the mapping from an engine name to the
adapter that knows how to drive it.  The second is the table of engines that
are *documented as unsupported*, each with the reason.

The second table is a feature, not an embarrassment.  A pipeline that
re-implements a research workspace will be asked "why not RFdiffusion3?" and
"why not boltzgen?", and the honest answer - "the wheels are manylinux_2_28
and this host has glibc 2.17" - is worth more than silence.  It also stops
the same investigation from being repeated once per campaign.

The reasons below describe the constraints of the reference cluster.  They
are about packaging and network reachability, not about the quality of the
engines: every engine listed here is a perfectly good engine somewhere else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from .base import Adapter, EngineConfig, EngineSpec
from .bindcraft2 import BindCraft2Adapter
from .bindcraft_v1 import BindCraftV1Adapter
from .boltz2 import Boltz2Adapter
from .esmfold2 import ESMFold2Adapter
from .proteinmpnn import ProteinMPNNAdapter
from .rfd4 import RFD4Adapter
from .rfdiffusion1 import RFdiffusion1Adapter

__all__ = [
    "ALIASES",
    "UNSUPPORTED_ENGINES",
    "get_engine",
    "list_engines",
    "unsupported_reason",
]

#: Canonical name -> adapter class.
_ADAPTERS: dict[str, type[Adapter]] = {
    BindCraftV1Adapter.spec.name: BindCraftV1Adapter,
    BindCraft2Adapter.spec.name: BindCraft2Adapter,
    RFdiffusion1Adapter.spec.name: RFdiffusion1Adapter,
    RFD4Adapter.spec.name: RFD4Adapter,
    ProteinMPNNAdapter.spec.name: ProteinMPNNAdapter,
    Boltz2Adapter.spec.name: Boltz2Adapter,
    ESMFold2Adapter.spec.name: ESMFold2Adapter,
}

#: Shorter names that people actually type.
ALIASES: dict[str, str] = {
    "bindcraft": "bindcraft-v1",
    "bindcraft1": "bindcraft-v1",
    "bc1": "bindcraft-v1",
    "bc2": "bindcraft2",
    "rfdiffusion": "rfdiffusion1",
    "rfd1": "rfdiffusion1",
    "rfd4": "rfd4-proteina",
    "mpnn": "proteinmpnn",
    "boltz": "boltz2",
    "esmfold": "esmfold2",
}

#: Engines that are known but cannot run, and why.
UNSUPPORTED_ENGINES: dict[str, str] = {
    "rfdiffusion3": (
        "torch 2.13 ships only manylinux_2_28 wheels; the cluster's glibc "
        "2.17 cannot load them"
    ),
    "boltzgen": (
        "torch 2.13+cu130 ships only manylinux_2_28 wheels; the cluster's "
        "glibc 2.17 cannot load them"
    ),
    "boltz2-upstream": (
        "the pinned upstream release needs the CUDA 13 stack (nvidia-cublas "
        "13.x), which the cluster cannot install"
    ),
    "chai1": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "protenix_v1": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "protenix_v2": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "rosettafold3": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "af3_jax": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "mosaic": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "ef2inv": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "esmc": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "gpnstar": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "enformer": "CUDA 13 stack (nvidia-cublas 13.x) is not installable here",
    "atlasfold": "the weights live on huggingface.co, which the cluster cannot reach",
    "openfold3": "the weights live on huggingface.co, which the cluster cannot reach",
    "openfold3_ob0": "the weights live on huggingface.co, which the cluster cannot reach",
    "pxdesign": (
        "installable but not installed; the weights are on a third-party CDN "
        "and were never fetched"
    ),
    "opendde": "depends on manylinux_2_28 wheels that glibc 2.17 cannot load",
    "progen2": "depends on manylinux_2_28 wheels that glibc 2.17 cannot load",
}


def package_root() -> Path:
    """Directory that has to be on PYTHONPATH for this package to import."""
    import orthobinder

    return Path(orthobinder.__file__).resolve().parent.parent


def list_engines() -> list[EngineSpec]:
    """The engines this package can drive, in a stable order."""
    return [cls.spec for cls in _ADAPTERS.values()]


def unsupported_reason(name: str) -> str | None:
    """Why an engine is not supported, or None when it is supported."""
    canonical = ALIASES.get(name, name)
    return UNSUPPORTED_ENGINES.get(canonical) or UNSUPPORTED_ENGINES.get(name)


def get_engine(name: str, env: Mapping[str, str] | None = None) -> Adapter:
    """Return the adapter for an engine name.

    The adapter's paths come from the environment (see EngineConfig.from_env),
    so nothing about where an engine lives is baked into this package.

    Raises KeyError for an unknown name, and for a name that is on the
    unsupported list - the message then carries the reason.
    """
    canonical = ALIASES.get(name, name)
    reason = unsupported_reason(canonical)
    if reason is not None:
        raise KeyError(
            f"engine {name!r} is documented as unsupported: {reason}. "
            f"Supported engines: {', '.join(sorted(_ADAPTERS))}"
        )
    adapter_cls = _ADAPTERS.get(canonical)
    if adapter_cls is None:
        raise KeyError(
            f"unknown engine {name!r}; supported engines: "
            f"{', '.join(sorted(_ADAPTERS))}"
        )
    config = EngineConfig.from_env(adapter_cls.env_prefix, env)
    # Several adapters run "python -m orthobinder.engines.<name>" in the engine's
    # own interpreter, so this package has to be importable there. The caller
    # may need extra paths as well (ColabDesign for ProteinMPNN, say), so the
    # package root is appended rather than used as a default.
    paths = tuple(config.python_paths)
    root = package_root()
    if root not in paths:
        config = replace(config, python_paths=paths + (root,))
    return adapter_cls(config=config)
