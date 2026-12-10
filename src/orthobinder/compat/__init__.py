"""Environment compatibility layer.

Two things live here, and both exist because of the same problem: on an old
Linux host - CentOS 7 with glibc 2.17 - the published install instructions
for protein design engines do not work, and the failure is not obvious.

* orthobinder.compat.pins is the machine-readable answer: which engine needs
  which Python, which package versions, which upstream requirement had to be
  relaxed and why, and which weights it needs.
* orthobinder.compat.doctor checks a live host against that answer and tells
  you what is wrong and what to do about it.

The narrative behind both is in docs/compat-centos7.md.

A note on names: this package exports a function called doctor and also
contains a module called doctor. The function is what you usually want, and
it is the one this package binds:

    from orthobinder.compat import doctor          # the function
    from orthobinder.compat.doctor import Probes   # the module

The names below are bound eagerly and deliberately: binding them lazily
would let the submodule shadow the function, depending on which import ran
first. One consequence is that `import orthobinder.compat.doctor as m` gives
the *function*, because Python resolves that form by attribute lookup on the
package. Use `from orthobinder.compat.doctor import ...` to reach the module.
"""

from __future__ import annotations

from .doctor import (
    DoctorReport,
    EngineCheck,
    EnginePaths,
    Finding,
    GpuInfo,
    NetworkCheck,
    Probes,
    Severity,
    doctor,
    main,
    print_report,
    render_report,
)
from .pins import (
    PIN_MATRIX,
    EnginePin,
    EngineStatus,
    PackagePin,
    WeightSpec,
    as_dict,
    engine_names,
    get_engine_pin,
    pin_matrix,
)

__all__ = [
    "PIN_MATRIX",
    "DoctorReport",
    "EngineCheck",
    "EnginePaths",
    "EnginePin",
    "EngineStatus",
    "Finding",
    "GpuInfo",
    "NetworkCheck",
    "PackagePin",
    "Probes",
    "Severity",
    "WeightSpec",
    "as_dict",
    "doctor",
    "engine_names",
    "get_engine_pin",
    "main",
    "pin_matrix",
    "print_report",
    "render_report",
]
