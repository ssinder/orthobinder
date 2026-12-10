"""Environment health check for a binder-design host.

The doctor answers one question: why does this environment not work? It checks
the four things that actually break on an old cluster - the C library, the
Python version, GPU visibility, and network reachability - and then checks
that every engine you intend to run has its interpreter and its weights on
disk.

Every external interaction goes through Probes, a bundle of small callables.
That is what makes doctor() testable with no GPU and no network: a test
injects probes that pretend to be a glibc 2.17 host with a blocked network,
and the report is deterministic.

Every finding carries an action. A report that says "glibc is old" without
saying what to do about it is a report nobody acts on.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .pins import PIN_MATRIX, EnginePin, get_engine_pin

__all__ = [
    "NETWORK_ENDPOINTS",
    "DoctorReport",
    "EngineCheck",
    "EnginePaths",
    "Finding",
    "GpuInfo",
    "NetworkCheck",
    "Probes",
    "Severity",
    "doctor",
    "print_report",
    "render_report",
]


#: The Python version orthobinder itself supports.
MIN_PYTHON = (3, 10)

#: glibc version from which manylinux_2_28 wheels can be loaded.
MANYLINUX_2_28_GLIBC = (2, 28)

#: Network endpoints that have to be reachable for an install to work.
#: Each entry is (key, human label, URL used for the reachability probe).
NETWORK_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("pypi", "PyPI", "https://pypi.org/simple/"),
    ("conda-forge", "conda-forge", "https://conda.anaconda.org/conda-forge/"),
    ("github", "github.com", "https://github.com/"),
    ("huggingface", "huggingface.co", "https://huggingface.co/"),
    ("bioconda", "bioconda", "https://conda.anaconda.org/bioconda/"),
)

#: What to do when each endpoint is unreachable. The mirrors named here are
#: generic (a local or institutional mirror); the reference cluster solved
#: this by vendoring upstream tarballs and pre-seeding caches.
_NETWORK_ACTIONS: Mapping[str, str] = {
    "pypi": (
        "Point pip at a reachable mirror (PIP_INDEX_URL) or pre-download the "
        "wheels onto this host. Note that the biopython distribution is named "
        "'biopython'; 'pip install Bio' fetches an unrelated legacy package."
    ),
    "conda-forge": (
        "Point conda/mamba at a reachable conda-forge mirror, or rebuild the "
        "environment from an export that already resolves on another host."
    ),
    "github": (
        "Use the upstream source tarball vendored with the engine bundle, or "
        "fetch it through a mirror. GitHub being blocked is usually not the "
        "blocker - the weights are."
    ),
    "huggingface": (
        "Pre-seed the Hugging Face cache from a host that can reach the hub, "
        "or point HF_HOME at a shared copy."
    ),
    "bioconda": (
        "Reuse a binary that is already installed, or take mmseqs2 from "
        "another source; bioconda-only tools have no conda-forge equivalent."
    ),
}


class Severity(str, Enum):
    """How bad a finding is.

    OK means the check passed. WARN means it will bite later. FAIL means
    something is already broken.
    """

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"

    @property
    def rank(self) -> int:
        """Sort key; higher is worse."""
        return {"ok": 0, "warn": 1, "fail": 2}[self.value]


@dataclass(frozen=True)
class Finding:
    """One checked fact and what to do about it.

    Attributes:
        key: stable identifier, unique within a report, e.g. "network.pypi".
        topic: which part of the environment was checked.
        title: short label for the check.
        status: severity of the outcome.
        detail: what was observed.
        action: what to do about it. Never empty - for a passing check this
            says that no action is needed.
    """

    key: str
    topic: str
    title: str
    status: Severity
    detail: str
    action: str

    @property
    def ok(self) -> bool:
        """True when the check passed."""
        return self.status is Severity.OK

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view of this finding."""
        return {
            "key": self.key,
            "topic": self.topic,
            "title": self.title,
            "status": self.status.value,
            "detail": self.detail,
            "action": self.action,
        }


@dataclass(frozen=True)
class GpuInfo:
    """What nvidia-smi reported.

    Attributes:
        available: whether a usable NVIDIA GPU was visible.
        devices: one short description per visible device.
        driver: driver version string, when reported.
        detail: the raw reason when no device was found.
    """

    available: bool
    devices: tuple[str, ...] = ()
    driver: str = ""
    detail: str = ""


@dataclass(frozen=True)
class NetworkCheck:
    """Reachability of one network endpoint.

    Attributes:
        key: endpoint key.
        label: human-readable name.
        url: the URL that was probed.
        reachable: whether the probe succeeded.
        detail: what happened.
        action: what to do if it is not reachable.
    """

    key: str
    label: str
    url: str
    reachable: bool
    detail: str
    action: str

    @property
    def status(self) -> Severity:
        """A reachable endpoint is OK; an unreachable one is a failure."""
        return Severity.OK if self.reachable else Severity.FAIL


@dataclass(frozen=True)
class EnginePaths:
    """Where an engine lives on this host.

    Attributes:
        interpreter: path to the Python interpreter that runs the engine.
        weights: mapping of weight name to its path on disk.
    """

    interpreter: str | None = None
    weights: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineCheck:
    """The result of checking one engine.

    Attributes:
        engine: engine key, as in the pin matrix.
        name: display name.
        status: overall severity for this engine.
        interpreter: path that was checked, if any.
        interpreter_found: whether the interpreter is present and executable.
        interpreter_version: version the interpreter reported, when known.
        weights: mapping of weight name to whether it was found on disk.
        findings: the individual findings for this engine.
    """

    engine: str
    name: str
    status: Severity
    interpreter: str | None = None
    interpreter_found: bool = False
    interpreter_version: str | None = None
    weights: Mapping[str, bool] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view of this engine check."""
        return {
            "engine": self.engine,
            "name": self.name,
            "status": self.status.value,
            "interpreter": self.interpreter,
            "interpreter_found": self.interpreter_found,
            "interpreter_version": self.interpreter_version,
            "weights": dict(self.weights),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class DoctorReport:
    """The full report.

    Attributes:
        glibc: glibc version string, or None when it could not be determined.
        python_version: the running Python version.
        gpu: what the GPU probe found.
        network: one entry per probed endpoint.
        engines: one entry per engine that was checked.
        findings: every finding, host-level first then per engine.
    """

    glibc: str | None
    python_version: str
    gpu: GpuInfo
    network: tuple[NetworkCheck, ...] = ()
    engines: tuple[EngineCheck, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def status(self) -> Severity:
        """Overall severity: the worst finding in the report."""
        worst = Severity.OK
        for finding in self.findings:
            if finding.status.rank > worst.rank:
                worst = finding.status
        return worst

    @property
    def ok(self) -> bool:
        """True when nothing is wrong and nothing is at risk."""
        return self.status is Severity.OK

    def failures(self) -> tuple[Finding, ...]:
        """Only the findings that describe something already broken."""
        return tuple(f for f in self.findings if f.status is Severity.FAIL)

    def warnings(self) -> tuple[Finding, ...]:
        """Only the findings that describe something that will bite later."""
        return tuple(f for f in self.findings if f.status is Severity.WARN)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view of the whole report."""
        return {
            "status": self.status.value,
            "glibc": self.glibc,
            "python_version": self.python_version,
            "gpu": {
                "available": self.gpu.available,
                "devices": list(self.gpu.devices),
                "driver": self.gpu.driver,
                "detail": self.gpu.detail,
            },
            "network": [
                {
                    "key": c.key,
                    "label": c.label,
                    "url": c.url,
                    "reachable": c.reachable,
                    "detail": c.detail,
                    "action": c.action,
                }
                for c in self.network
            ],
            "engines": [e.to_dict() for e in self.engines],
            "findings": [f.to_dict() for f in self.findings],
        }


# --- default probes --------------------------------------------------------


def _probe_glibc_version() -> str | None:
    """glibc version, or None on a non-glibc system."""
    try:
        name, version = platform.libc_ver()
    except Exception:  # pragma: no cover - platform dependent
        return None
    if name == "glibc" and version:
        return version
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):  # pragma: no cover
        return None
    return raw.split()[-1] if raw else None


def _probe_python_version() -> str:
    """The running Python version."""
    return platform.python_version()


def _probe_nvidia_smi() -> str | None:
    """Raw nvidia-smi output, or None when the tool is missing or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _probe_http_ok(url: str, timeout: float = 5.0) -> bool:
    """True when a HEAD request to the URL succeeds."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 400
    except urllib.error.HTTPError as exc:
        # A server that rejects HEAD but serves GET is reachable enough.
        return exc.code < 500
    except Exception:
        return False


def _probe_path_exists(path: str) -> bool:
    """True when the path exists on disk."""
    return Path(path).exists()


def _probe_path_executable(path: str) -> bool:
    """True when the path exists and is executable."""
    return Path(path).exists() and os.access(path, os.X_OK)


def _probe_interpreter_version(path: str) -> str | None:
    """Version reported by the interpreter at the given path."""
    try:
        proc = subprocess.run([path, "-V"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (proc.stderr or proc.stdout or "").strip()
    if not text:
        return None
    parts = text.split()
    return parts[-1] if parts else None


@dataclass(frozen=True)
class Probes:
    """The external lookups the doctor performs.

    Every field is a callable, so a test can replace any subset of them with
    a stub and get a deterministic report without a GPU or without a network.

    Attributes:
        glibc_version: returns the glibc version, or None.
        python_version: returns the running Python version.
        nvidia_smi: returns raw nvidia-smi output, or None when unavailable.
        http_ok: returns True when the URL is reachable.
        path_exists: returns True when the path exists.
        path_executable: returns True when the path exists and is executable.
        interpreter_version: returns the version an interpreter reports.
    """

    glibc_version: Callable[[], str | None] = _probe_glibc_version
    python_version: Callable[[], str] = _probe_python_version
    nvidia_smi: Callable[[], str | None] = _probe_nvidia_smi
    http_ok: Callable[[str], bool] = _probe_http_ok
    path_exists: Callable[[str], bool] = _probe_path_exists
    path_executable: Callable[[str], bool] = _probe_path_executable
    interpreter_version: Callable[[str], str | None] = _probe_interpreter_version


# --- helpers ---------------------------------------------------------------


def _parse_version(text: str | None) -> tuple[int, ...] | None:
    """Parse a dotted version into a comparable tuple, or None."""
    if not text:
        return None
    parts: list[int] = []
    for chunk in text.split("."):
        digits = ""
        for char in chunk:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def _version_lt(a: tuple[int, ...] | None, b: tuple[int, ...]) -> bool:
    """True when a is older than b. An unknown version counts as older."""
    if a is None:
        return True
    return a < b


def _glibc_finding(glibc: str | None) -> Finding:
    """Check the C library version against the manylinux_2_28 boundary."""
    parsed = _parse_version(glibc)
    if glibc is None:
        return Finding(
            key="host.glibc",
            topic="host",
            title="C library (glibc) version",
            status=Severity.WARN,
            detail="the glibc version could not be determined",
            action=(
                "Check it by hand with 'ldd --version'. Until it is known, "
                "assume every manylinux_2_28 wheel is unusable and stay on the "
                "pinned versions."
            ),
        )
    if _version_lt(parsed, MANYLINUX_2_28_GLIBC):
        return Finding(
            key="host.glibc",
            topic="host",
            title="C library (glibc) version",
            status=Severity.WARN,
            detail=(
                "glibc " + glibc + " is older than 2.28; wheels tagged "
                "manylinux_2_28 (jaxlib 0.11, torch 2.11 and newer) cannot be "
                "loaded here, and pip's fallback to a source build fails on "
                "the system GCC 4.8.5"
            ),
            action=(
                "Use the pinned versions in orthobinder.compat.pins (jax 0.5.3 "
                "with cuDNN 9.5.0.50, torch 2.6.0, numpy 1.26.4), or move the "
                "workload to a host with glibc 2.28 or newer."
            ),
        )
    return Finding(
        key="host.glibc",
        topic="host",
        title="C library (glibc) version",
        status=Severity.OK,
        detail="glibc " + glibc + " can load manylinux_2_28 wheels",
        action="No action needed.",
    )


def _python_finding(version: str) -> Finding:
    """Check the running Python against the supported range."""
    parsed = _parse_version(version)
    if _version_lt(parsed, MIN_PYTHON):
        return Finding(
            key="host.python",
            topic="host",
            title="Python version",
            status=Severity.FAIL,
            detail=(
                "Python " + version + " is older than 3.10, which orthobinder "
                "requires"
            ),
            action="Use Python 3.10 or newer for this environment.",
        )
    return Finding(
        key="host.python",
        topic="host",
        title="Python version",
        status=Severity.OK,
        detail="Python " + version,
        action="No action needed.",
    )


def _gpu_check(probes: Probes) -> tuple[GpuInfo, Finding]:
    """Run the GPU probe and turn it into a finding."""
    raw = probes.nvidia_smi()
    if raw is None:
        return (
            GpuInfo(
                available=False,
                detail="nvidia-smi was not found or did not report a device",
            ),
            Finding(
                key="host.gpu",
                topic="host",
                title="GPU visibility",
                status=Severity.FAIL,
                detail="nvidia-smi is unavailable, so no NVIDIA GPU is visible",
                action=(
                    "Install the NVIDIA driver and check that the device nodes "
                    "exist. Until then the design engines cannot run; the "
                    "scoring steps on CPU are the only usable part."
                ),
            ),
        )
    devices: list[str] = []
    driver = ""
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        columns = [c.strip() for c in line.split(",")]
        name = columns[0] if columns else line.strip()
        memory = columns[1] if len(columns) > 1 else ""
        devices.append(name + " (" + memory + ")" if memory else name)
        if len(columns) > 2 and not driver:
            driver = columns[2]
    if not devices:
        return (
            GpuInfo(available=False, detail="nvidia-smi reported no devices"),
            Finding(
                key="host.gpu",
                topic="host",
                title="GPU visibility",
                status=Severity.FAIL,
                detail="nvidia-smi ran but reported no devices",
                action=(
                    "Check CUDA_VISIBLE_DEVICES and whether the device is busy "
                    "with another user's job."
                ),
            ),
        )
    return (
        GpuInfo(available=True, devices=tuple(devices), driver=driver),
        Finding(
            key="host.gpu",
            topic="host",
            title="GPU visibility",
            status=Severity.OK,
            detail=(
                str(len(devices))
                + " device(s): "
                + "; ".join(devices)
                + (", driver " + driver if driver else "")
            ),
            action="No action needed.",
        ),
    )


def _network_checks(probes: Probes) -> list[NetworkCheck]:
    """Probe every endpoint and describe what to do when one is down."""
    checks: list[NetworkCheck] = []
    for key, label, url in NETWORK_ENDPOINTS:
        reachable = bool(probes.http_ok(url))
        checks.append(
            NetworkCheck(
                key=key,
                label=label,
                url=url,
                reachable=reachable,
                detail="reachable" if reachable else "not reachable",
                action=(
                    "No action needed."
                    if reachable
                    else _NETWORK_ACTIONS.get(
                        key, "Use a mirror or a vendored copy."
                    )
                ),
            )
        )
    return checks


def _engine_check(
    engine: str,
    paths: EnginePaths,
    probes: Probes,
    pin: EnginePin | None,
) -> EngineCheck:
    """Check that an engine's interpreter and weights are on this host."""
    findings: list[Finding] = []
    interpreter = paths.interpreter
    interpreter_found = False
    interpreter_version: str | None = None

    if interpreter is None:
        findings.append(
            Finding(
                key="engine." + engine + ".interpreter",
                topic="engine",
                title=engine + ": interpreter",
                status=Severity.WARN,
                detail="no interpreter path was given for this engine",
                action=(
                    "Point the engine at the interpreter that runs it, then "
                    "re-run the doctor."
                ),
            )
        )
    else:
        interpreter_found = bool(
            probes.path_exists(interpreter) and probes.path_executable(interpreter)
        )
        if interpreter_found:
            interpreter_version = probes.interpreter_version(interpreter)
        findings.append(
            Finding(
                key="engine." + engine + ".interpreter",
                topic="engine",
                title=engine + ": interpreter",
                status=Severity.OK if interpreter_found else Severity.FAIL,
                detail=(
                    interpreter + " (" + str(interpreter_version) + ")"
                    if interpreter_found and interpreter_version
                    else (
                        interpreter
                        if interpreter_found
                        else interpreter + " is missing or not executable"
                    )
                ),
                action=(
                    "No action needed."
                    if interpreter_found
                    else "Create the environment, or point this engine at an "
                    "existing one."
                ),
            )
        )
        expected = pin.python if pin is not None else None
        actual = _parse_version(interpreter_version)
        wanted = _parse_version(expected)
        if interpreter_found and wanted is not None and actual is not None:
            if actual[:2] != wanted[:2]:
                findings.append(
                    Finding(
                        key="engine." + engine + ".python",
                        topic="engine",
                        title=engine + ": Python version",
                        status=Severity.FAIL,
                        detail=(
                            "the interpreter reports Python "
                            + str(interpreter_version)
                            + ", but this engine is pinned to "
                            + str(expected)
                        ),
                        action=(
                            "Build the environment on Python "
                            + str(expected)
                            + "; a different minor version will not resolve "
                            "to the same wheels."
                        ),
                    )
                )

    weights_found: dict[str, bool] = {}
    declared = pin.weights if pin is not None else ()
    declared_names = {w.name for w in declared}
    weight_names = list(declared_names) + [n for n in paths.weights if n not in declared_names]
    for weight in weight_names:
        spec = next((w for w in declared if w.name == weight), None)
        required = spec.required if spec is not None else True
        path = paths.weights.get(weight)
        if path is None:
            weights_found[weight] = False
            findings.append(
                Finding(
                    key="engine." + engine + ".weight." + weight,
                    topic="engine",
                    title=engine + ": weight " + weight,
                    status=Severity.WARN,
                    detail="no path was given for this weight",
                    action=(
                        "Point the doctor at the "
                        + weight
                        + " weight directory, or fetch it if the host has "
                        "never had it."
                    ),
                )
            )
            continue
        found = bool(probes.path_exists(path))
        weights_found[weight] = found
        if found:
            status = Severity.OK
            detail = path
            action = "No action needed."
        elif required:
            status = Severity.FAIL
            detail = path + " does not exist"
            action = (
                "Fetch the "
                + weight
                + " weights and place them at "
                + path
                + ". A missing weight fails late, usually after the "
                "expensive step."
            )
        else:
            status = Severity.WARN
            detail = path + " does not exist, but this weight is optional"
            action = "Install it if the engine needs it; it is optional."
        findings.append(
            Finding(
                key="engine." + engine + ".weight." + weight,
                topic="engine",
                title=engine + ": weight " + weight,
                status=status,
                detail=detail,
                action=action,
            )
        )

    status = Severity.OK
    for finding in findings:
        if finding.status.rank > status.rank:
            status = finding.status
    name = pin.engine if pin is not None else engine
    return EngineCheck(
        engine=engine,
        name=name,
        status=status,
        interpreter=interpreter,
        interpreter_found=interpreter_found,
        interpreter_version=interpreter_version,
        weights=weights_found,
        findings=tuple(findings),
    )


# --- the public entry point ------------------------------------------------


def doctor(
    engines: Mapping[str, EnginePaths] | None = None,
    *,
    probes: Probes | None = None,
    check_network: bool = True,
    check_gpu: bool = True,
    extra_engines: Iterable[str] = (),
) -> DoctorReport:
    """Check the environment and return a structured report.

    Args:
        engines: mapping of engine key to the paths where that engine lives.
            An engine listed here is checked for its interpreter and weights.
        probes: the external lookups to use. Defaults to the real ones; tests
            inject stubs so the report needs no GPU and no network.
        check_network: probe the package and model hosts. Turn this off on a
            machine that must not make any outbound request.
        check_gpu: run the nvidia-smi probe.
        extra_engines: engine keys from the pin matrix to report on even when
            no paths are given for them.

    Returns:
        A DoctorReport. The report is a value: it holds no open handles and
        does not change after it is returned.
    """
    probes = probes if probes is not None else Probes()

    glibc = probes.glibc_version()
    python_version = probes.python_version()

    host_findings: list[Finding] = [
        _glibc_finding(glibc),
        _python_finding(python_version),
    ]

    if check_gpu:
        gpu, gpu_finding = _gpu_check(probes)
        host_findings.append(gpu_finding)
    else:
        gpu = GpuInfo(available=False, detail="GPU check was skipped")
        host_findings.append(
            Finding(
                key="host.gpu",
                topic="host",
                title="GPU visibility",
                status=Severity.WARN,
                detail="the GPU check was skipped",
                action=(
                    "Run the doctor without check_gpu=False before a real job."
                ),
            )
        )

    network: tuple[NetworkCheck, ...] = ()
    if check_network:
        checks = _network_checks(probes)
        network = tuple(checks)
        for check in checks:
            host_findings.append(
                Finding(
                    key="network." + check.key,
                    topic="network",
                    title=check.label + " reachable",
                    status=check.status,
                    detail=check.detail,
                    action=check.action,
                )
            )
    else:
        host_findings.append(
            Finding(
                key="network",
                topic="network",
                title="Network reachability",
                status=Severity.WARN,
                detail="the network check was skipped",
                action=(
                    "Run the doctor without check_network=False on a host "
                    "that has network."
                ),
            )
        )

    engine_checks: list[EngineCheck] = []
    requested: dict[str, EnginePaths] = dict(engines or {})
    for key in extra_engines:
        requested.setdefault(key, EnginePaths())
    for key, paths in requested.items():
        pin: EnginePin | None = PIN_MATRIX.get(key)
        if pin is None:
            try:
                pin = get_engine_pin(key)
            except KeyError:
                pin = None
        engine_checks.append(_engine_check(key, paths, probes, pin))

    findings = list(host_findings)
    for check in engine_checks:
        findings.extend(check.findings)

    return DoctorReport(
        glibc=glibc,
        python_version=python_version,
        gpu=gpu,
        network=network,
        engines=tuple(engine_checks),
        findings=tuple(findings),
    )


# --- rendering -------------------------------------------------------------

_STATUS_LABEL = {
    Severity.OK: "ok",
    Severity.WARN: "warn",
    Severity.FAIL: "FAIL",
}


def render_report(report: DoctorReport) -> str:
    """Render a report as plain text for a terminal or a log file."""
    lines: list[str] = []
    lines.append("orthobinder environment doctor")
    lines.append("=" * 28)
    lines.append("overall: " + _STATUS_LABEL[report.status])
    lines.append("glibc:   " + (report.glibc or "unknown"))
    lines.append("python:  " + report.python_version)
    gpu = report.gpu
    if gpu.available:
        lines.append(
            "gpu:     " + str(len(gpu.devices)) + " device(s): " + "; ".join(gpu.devices)
        )
    else:
        lines.append("gpu:     none (" + gpu.detail + ")")
    lines.append("")

    if report.network:
        lines.append("network")
        lines.append("-" * 7)
        for check in report.network:
            state = "ok  " if check.reachable else "FAIL"
            lines.append(
                "  [" + state + "] " + check.label + " (" + check.url + "): " + check.detail
            )
            if not check.reachable:
                lines.append("         -> " + check.action)
        lines.append("")

    if report.engines:
        lines.append("engines")
        lines.append("-" * 7)
        for check in report.engines:
            lines.append(
                "  [" + _STATUS_LABEL[check.status] + "] " + check.name + " (" + check.engine + ")"
            )
            for finding in check.findings:
                lines.append("      - " + finding.title + ": " + finding.detail)
                if finding.status is not Severity.OK:
                    lines.append("        -> " + finding.action)
        lines.append("")

    problems = [f for f in report.findings if f.status is not Severity.OK]
    if problems:
        lines.append("what to do")
        lines.append("-" * 9)
        for finding in problems:
            lines.append(
                "  [" + _STATUS_LABEL[finding.status] + "] " + finding.title + ": " + finding.detail
            )
            lines.append("      -> " + finding.action)
        lines.append("")

    return "\n".join(lines)


def print_report(report: DoctorReport, stream: Any = None) -> None:
    """Print a rendered report to a stream (stdout by default)."""
    print(render_report(report), file=stream if stream is not None else sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: print the report, exit non-zero if broken.

    This is meant to be called from the package's own command line interface
    rather than run as a module, because importing the package already
    imports this module.

    Usage:
        python -c "from orthobinder.compat.doctor import main; main()"

    Args:
        argv: argument list, or None to read sys.argv.

    Returns:
        0 when the host passed every check, 1 otherwise.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="orthobinder doctor",
        description="Check whether this host can run the orthobinder design engines.",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="do not probe the package and model hosts",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="do not run nvidia-smi",
    )
    args = parser.parse_args(argv)

    report = doctor(check_network=not args.no_network, check_gpu=not args.no_gpu)
    print_report(report)
    return 0 if report.ok else 1
