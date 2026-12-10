"""Engine adapters for the external design engines.

The public surface is deliberately small:

    get_engine(name)     the adapter for one engine, configured from the
                         environment
    list_engines()       what is available
    EngineSpec           what an engine is and what it can do
    EngineConfig         where an engine lives
    Job                  a planned command line
    DesignRecord         what an engine produced
    ScoredDesign         a design plus independently rescored numbers

An adapter never runs an engine: it plans, it checks and it parses.  See
orthobinder.engines.base for the reasoning.
"""

from __future__ import annotations

from .base import (
    Adapter,
    Capabilities,
    CheckReport,
    DesignRecord,
    DesignRequest,
    EngineConfig,
    EngineRole,
    EngineSpec,
    Hotspot,
    Job,
    ScoredDesign,
    is_adapter,
)
from .registry import (
    ALIASES,
    UNSUPPORTED_ENGINES,
    get_engine,
    list_engines,
    unsupported_reason,
)

__all__ = [
    "ALIASES",
    "Adapter",
    "Capabilities",
    "CheckReport",
    "DesignRecord",
    "DesignRequest",
    "EngineConfig",
    "EngineRole",
    "EngineSpec",
    "Hotspot",
    "Job",
    "ScoredDesign",
    "UNSUPPORTED_ENGINES",
    "get_engine",
    "is_adapter",
    "list_engines",
    "unsupported_reason",
]
