"""Tests for the compatibility layer.

Two invariants carry most of the weight:

* every engine in the pin matrix carries a reason, and every pinned package
  carries a reason. A pin without a reason is folklore, and folklore is what
  makes a cluster unusable by the next person;
* the doctor is a pure function of its probes, so a glibc 2.17 host with a
  blocked network can be described exactly, on any machine, without a GPU and
  without a network.

The concrete facts asserted here - jax 0.5.3 with cuDNN 9.5.0.50, numpy below
2.0 for Boltz-2, torch 2.6.0 for RFD4 - are the pins that were established
the hard way on a CentOS 7 host. They are asserted so that an innocent
"upgrade to latest" cannot quietly undo them.
"""

from __future__ import annotations

import json

import pytest

from orthobinder.compat import (
    PIN_MATRIX,
    DoctorReport,
    EnginePaths,
    EngineStatus,
    Probes,
    Severity,
    as_dict,
    doctor,
    engine_names,
    get_engine_pin,
    main,
    pin_matrix,
    print_report,
    render_report,
)
from orthobinder.compat.pins import CUDNN_PIN, JAX_PIN, NUMPY_1X_PIN

REQUIRED_ENGINES = (
    "bindcraft-v1",
    "bindcraft2",
    "rfdiffusion1",
    "rfd4-proteina",
    "proteinmpnn",
    "boltz2",
    "esmfold2",
)


# --- pin matrix ------------------------------------------------------------


def test_all_required_engines_are_present():
    for key in REQUIRED_ENGINES:
        assert key in PIN_MATRIX
        assert get_engine_pin(key).key == key


def test_every_engine_carries_a_reason():
    """The reason is the point of the matrix; an empty one is a bug."""
    for key, entry in PIN_MATRIX.items():
        assert entry.reason.strip(), f"{key} has no reason"
        assert len(entry.reason.strip()) > 20, f"{key} reason is too thin to act on"


def test_every_package_pin_carries_a_reason():
    for key, entry in PIN_MATRIX.items():
        for pin in entry.packages:
            assert pin.reason.strip(), f"{key}/{pin.name} has no reason"


def test_not_installable_engines_still_explain_themselves():
    blocked = [e for e in PIN_MATRIX.values() if e.status is EngineStatus.NOT_INSTALLABLE]
    assert blocked, "the matrix should record engines that cannot be installed"
    for entry in blocked:
        assert entry.reason.strip()
        assert entry.python is None
        assert not entry.installable


def test_a_relaxed_requirement_is_always_paired_with_a_reason():
    for key, entry in PIN_MATRIX.items():
        if entry.relaxed_requirement is not None:
            assert entry.relaxed_requirement.strip(), f"{key} has an empty relaxation"
            assert entry.status is not EngineStatus.WORKS, (
                f"{key} relaxes a requirement but claims to work as published"
            )


def test_every_engine_declares_a_python_version_when_installable():
    for key, entry in PIN_MATRIX.items():
        if entry.installable:
            assert entry.python, f"{key} does not say which Python works"
            parts = entry.python.split(".")
            assert len(parts) == 2 and all(p.isdigit() for p in parts)


def test_every_engine_declares_the_weights_it_needs():
    for key, entry in PIN_MATRIX.items():
        if entry.installable:
            assert entry.weights, f"{key} does not say which weights it needs"
        for weight in entry.weights:
            assert weight.name.strip()
            assert weight.description.strip()
            assert weight.origin.strip()


def test_weight_names_are_unique_within_an_engine():
    for key, entry in PIN_MATRIX.items():
        names = [w.name for w in entry.weights]
        assert len(names) == len(set(names)), f"{key} has duplicate weight names"


def test_bindcraft2_pins_jax_to_the_glibc_2_17_compatible_release():
    """jax 0.11 needs glibc 2.28; 0.5.3 is the newest that installs here."""
    entry = get_engine_pin("bindcraft2")
    assert entry.status is EngineStatus.DEGRADED
    assert entry.relaxed_requirement is not None
    assert "0.11" in entry.relaxed_requirement

    for name in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
        pin = entry.package(name)
        assert pin is not None, f"{name} is not pinned for BindCraft2"
        assert pin.version == JAX_PIN

    cudnn = entry.package("nvidia-cudnn-cu12")
    assert cudnn is not None
    assert cudnn.version == CUDNN_PIN
    assert "9.5" in cudnn.version


def test_bindcraft2_says_the_jax_release_and_the_cudnn_release_are_paired():
    entry = get_engine_pin("bindcraft2")
    jax = entry.package("jax")
    cudnn = entry.package("nvidia-cudnn-cu12")
    assert jax is not None and cudnn is not None
    # A jax that needs a cuDNN the host cannot install is the classic trap.
    assert "cuDNN" in jax.reason
    assert "manylinux_2_28" in cudnn.reason


def test_boltz2_keeps_numpy_below_two():
    """Boltz-2 hard-requires numpy >= 1.26, < 2.0; upgrading numpy breaks it."""
    entry = get_engine_pin("boltz2")
    numpy = entry.package("numpy")
    assert numpy is not None
    assert numpy.version == NUMPY_1X_PIN
    assert float(numpy.version.split(".")[0]) < 2
    assert "numpy >= 1.26, < 2.0" in numpy.reason


def test_rfd4_relaxes_the_upstream_torch_requirement_to_2_6():
    entry = get_engine_pin("rfd4-proteina")
    assert entry.status is EngineStatus.DEGRADED
    assert "2.11" in entry.relaxed_requirement
    torch = entry.package("torch")
    assert torch is not None
    assert torch.version.startswith("2.6.0")
    assert "manylinux_2_28" in torch.reason


def test_rfd4_records_the_four_compatibility_patches():
    entry = get_engine_pin("rfd4-proteina")
    joined = " ".join(entry.notes)
    for symbol in (
        "has_static_value",
        "torch.optim.Muon",
        "to_cif_string",
        "connect_via_residue_names",
        "superimpose",
    ):
        assert symbol in joined, f"{symbol} is not mentioned in the RFD4 notes"


def test_the_wrong_biopython_package_name_is_called_out():
    """'pip install Bio' installs an unrelated legacy package."""
    entry = get_engine_pin("bindcraft2")
    biopython = entry.package("biopython")
    assert biopython is not None
    assert "Bio" in biopython.reason
    assert "biopython" in biopython.reason.lower()
    # Nothing may be pinned to the package literally called Bio.
    for other in PIN_MATRIX.values():
        assert other.package("Bio") is None


def test_rfdiffusion1_records_that_both_checkpoints_are_needed():
    entry = get_engine_pin("rfdiffusion1")
    names = [w.name for w in entry.weights]
    assert len(names) == 2
    for weight in entry.weights:
        assert "both" in weight.note.lower()


def test_esmfold2_uses_the_pure_pytorch_fallback():
    entry = get_engine_pin("esmfold2")
    joined = " ".join(entry.notes)
    assert "flash-attn" in joined
    assert "transformer_engine" in joined
    assert "2.13" in entry.relaxed_requirement


def test_lookup_by_display_name_works():
    assert get_engine_pin("BindCraft2").key == "bindcraft2"
    assert get_engine_pin("bindcraft2").key == "bindcraft2"


def test_common_aliases_resolve_to_the_canonical_key():
    """People type the short names; the matrix keys are the canonical ones."""
    assert get_engine_pin("bc2").key == "bindcraft2"
    assert get_engine_pin("bindcraft").key == "bindcraft-v1"
    assert get_engine_pin("rfd4").key == "rfd4-proteina"
    assert get_engine_pin("mpnn").key == "proteinmpnn"
    # Spellings that differ only in punctuation.
    assert get_engine_pin("af3_jax").key == "af3-jax"
    assert get_engine_pin("protenix_v2").key == "protenix"


def test_unknown_engine_raises_with_the_known_names():
    with pytest.raises(KeyError) as excinfo:
        get_engine_pin("no-such-engine")
    assert "bindcraft2" in str(excinfo.value)


def test_the_doctor_name_resolves_to_the_function_from_the_package():
    """The package binds the function; the module is reached by a from-import.

    Both spellings have to work, and the function must win in the package
    namespace regardless of which import ran first.
    """
    import orthobinder.compat as compat

    assert compat.doctor is doctor
    assert callable(compat.doctor)
    # The module itself is still importable by path.
    from orthobinder.compat.doctor import Probes as ProbesFromModule

    assert ProbesFromModule is Probes


def test_the_matrix_is_read_only():
    with pytest.raises(TypeError):
        PIN_MATRIX["bindcraft2"] = get_engine_pin("bindcraft2")
    assert pin_matrix() is PIN_MATRIX


def test_engine_names_lists_installable_engines_first():
    names = engine_names()
    assert names.index("bindcraft2") < names.index("boltzgen")
    assert set(REQUIRED_ENGINES).issubset(names)


def test_the_matrix_serialises_to_json():
    data = as_dict()
    assert set(data) == set(PIN_MATRIX)
    assert json.loads(json.dumps(data))["bindcraft2"]["status"] == "degraded"
    entry = data["rfd4-proteina"]
    assert entry["packages"]
    assert entry["weights"]
    assert entry["relaxed_requirement"]


# --- doctor ----------------------------------------------------------------


def old_host_probes(**overrides) -> Probes:
    """Probes for a CentOS 7 host: glibc 2.17, no network, no GPU."""
    probes = {
        "glibc_version": lambda: "2.17",
        "python_version": lambda: "3.10.21",
        "nvidia_smi": lambda: None,
        "http_ok": lambda url: False,
        "path_exists": lambda path: False,
        "path_executable": lambda path: False,
        "interpreter_version": lambda path: None,
    }
    probes.update(overrides)
    return Probes(**probes)


def modern_host_probes(**overrides) -> Probes:
    """Probes for a current host: glibc 2.35, open network, one GPU."""
    probes = {
        "glibc_version": lambda: "2.35",
        "python_version": lambda: "3.12.4",
        "nvidia_smi": lambda: "NVIDIA A100-PCIE-40GB, 40960 MiB, 550.90.07",
        "http_ok": lambda url: True,
        "path_exists": lambda path: False,
        "path_executable": lambda path: False,
        "interpreter_version": lambda path: None,
    }
    probes.update(overrides)
    return Probes(**probes)


def test_doctor_is_pure_and_needs_no_gpu_or_network():
    """The report depends only on the probes it was handed."""
    report = doctor(probes=old_host_probes())
    assert isinstance(report, DoctorReport)
    assert report.glibc == "2.17"
    assert report.python_version == "3.10.21"
    assert report.gpu.available is False
    assert all(not c.reachable for c in report.network)


def test_an_old_host_is_flagged_for_its_glibc():
    report = doctor(probes=old_host_probes())
    finding = next(f for f in report.findings if f.key == "host.glibc")
    assert finding.status is Severity.WARN
    assert "2.28" in finding.detail
    assert "jax" in finding.action
    assert finding.action.strip()


def test_a_modern_host_passes_the_glibc_check():
    report = doctor(probes=modern_host_probes())
    finding = next(f for f in report.findings if f.key == "host.glibc")
    assert finding.status is Severity.OK


def test_an_unknown_glibc_is_a_warning_not_a_silent_pass():
    report = doctor(probes=old_host_probes(glibc_version=lambda: None))
    finding = next(f for f in report.findings if f.key == "host.glibc")
    assert finding.status is Severity.WARN
    assert finding.action.strip()


def test_a_blocked_network_produces_an_action_per_endpoint():
    report = doctor(probes=old_host_probes())
    network_findings = [f for f in report.findings if f.topic == "network"]
    assert len(network_findings) == 5
    for finding in network_findings:
        assert finding.status is Severity.FAIL
        assert finding.action.strip(), f"{finding.key} has no action"
    assert report.status is Severity.FAIL


def test_an_open_network_passes():
    report = doctor(probes=modern_host_probes())
    network_findings = [f for f in report.findings if f.topic == "network"]
    assert all(f.status is Severity.OK for f in network_findings)


def test_the_network_can_be_skipped():
    report = doctor(probes=old_host_probes(), check_network=False)
    assert report.network == ()
    skipped = next(f for f in report.findings if f.key == "network")
    assert skipped.status is Severity.WARN


def test_the_gpu_check_reports_the_devices_it_found():
    report = doctor(probes=modern_host_probes())
    assert report.gpu.available is True
    assert report.gpu.devices == ("NVIDIA A100-PCIE-40GB (40960 MiB)",)
    assert report.gpu.driver == "550.90.07"


def test_a_missing_gpu_is_a_failure_with_an_action():
    report = doctor(probes=modern_host_probes(nvidia_smi=lambda: None))
    finding = next(f for f in report.findings if f.key == "host.gpu")
    assert finding.status is Severity.FAIL
    assert finding.action.strip()


def test_the_gpu_check_can_be_skipped():
    report = doctor(probes=modern_host_probes(), check_gpu=False)
    finding = next(f for f in report.findings if f.key == "host.gpu")
    assert finding.status is Severity.WARN


def test_a_missing_interpreter_is_reported_against_the_right_engine():
    report = doctor(
        engines={"bindcraft2": EnginePaths(interpreter="/nowhere/bin/python")},
        probes=old_host_probes(),
    )
    check = report.engines[0]
    assert check.engine == "bindcraft2"
    assert check.interpreter_found is False
    finding = next(f for f in check.findings if f.key.endswith(".interpreter"))
    assert finding.status is Severity.FAIL
    assert finding.action.strip()


def test_a_present_interpreter_is_reported_ok():
    report = doctor(
        engines={"bindcraft2": EnginePaths(interpreter="/opt/venv/bin/python")},
        probes=old_host_probes(
            path_exists=lambda path: True,
            path_executable=lambda path: True,
            interpreter_version=lambda path: "3.12.1",
        ),
    )
    check = report.engines[0]
    assert check.interpreter_found is True
    assert check.interpreter_version == "3.12.1"
    finding = next(f for f in check.findings if f.key.endswith(".interpreter"))
    assert finding.status is Severity.OK


def test_a_wrong_python_minor_version_is_reported():
    report = doctor(
        engines={"bindcraft2": EnginePaths(interpreter="/opt/venv/bin/python")},
        probes=old_host_probes(
            path_exists=lambda path: True,
            path_executable=lambda path: True,
            interpreter_version=lambda path: "3.10.21",
        ),
    )
    finding = next(f for f in report.findings if f.key == "engine.bindcraft2.python")
    assert finding.status is Severity.FAIL
    assert "3.12" in finding.detail


def test_missing_weights_are_reported_against_the_engine():
    report = doctor(
        engines={
            "bindcraft2": EnginePaths(
                interpreter="/opt/venv/bin/python",
                weights={"alphafold2_params": "/nowhere/params"},
            )
        },
        probes=old_host_probes(
            path_exists=lambda path: path != "/nowhere/params",
            path_executable=lambda path: True,
            interpreter_version=lambda path: "3.12.1",
        ),
    )
    check = report.engines[0]
    assert check.weights["alphafold2_params"] is False
    finding = next(f for f in check.findings if f.key.endswith("alphafold2_params"))
    assert finding.status is Severity.FAIL
    assert "/nowhere/params" in finding.detail


def test_weights_the_caller_did_not_mention_are_reported_as_unknown():
    report = doctor(
        engines={"boltz2": EnginePaths()},
        probes=old_host_probes(),
    )
    check = next(c for c in report.engines if c.engine == "boltz2")
    assert "boltz2_checkpoint" in check.weights
    finding = next(f for f in check.findings if f.key.endswith("boltz2_checkpoint"))
    assert finding.status is Severity.WARN
    assert finding.action.strip()


def test_an_optional_weight_that_is_missing_only_warns():
    report = doctor(
        engines={
            "bindcraft2": EnginePaths(
                weights={"proteinmpnn_weights": "/nowhere/mpnn"}
            )
        },
        probes=old_host_probes(),
    )
    check = next(c for c in report.engines if c.engine == "bindcraft2")
    finding = next(f for f in check.findings if f.key.endswith("proteinmpnn_weights"))
    assert finding.status is Severity.WARN


def test_extra_engines_are_reported_even_without_paths():
    report = doctor(probes=old_host_probes(), extra_engines=["rfd4-proteina"])
    check = next(c for c in report.engines if c.engine == "rfd4-proteina")
    assert check.name == "RFD4-Proteina"
    finding = next(f for f in check.findings if f.key.endswith(".interpreter"))
    assert finding.status is Severity.WARN


def test_every_finding_is_actionable():
    """A finding without an action is a finding nobody can act on."""
    report = doctor(
        engines={"bindcraft2": EnginePaths(interpreter="/nowhere/python")},
        probes=old_host_probes(),
    )
    assert report.findings
    for finding in report.findings:
        assert finding.action.strip(), f"{finding.key} has no action"
        assert finding.detail.strip(), f"{finding.key} has no detail"
        assert finding.key
        assert finding.topic


def test_finding_keys_are_unique_within_a_report():
    report = doctor(
        engines={"bindcraft2": EnginePaths(), "boltz2": EnginePaths()},
        probes=old_host_probes(),
    )
    keys = [f.key for f in report.findings]
    assert len(keys) == len(set(keys))


def test_the_report_serialises_to_json():
    report = doctor(probes=old_host_probes(), extra_engines=["boltz2"])
    data = json.loads(json.dumps(report.to_dict()))
    assert data["status"] in {"ok", "warn", "fail"}
    assert data["glibc"] == "2.17"
    assert data["network"]
    assert data["engines"]


def test_failures_and_warnings_are_separated():
    report = doctor(probes=old_host_probes())
    assert report.failures()
    assert all(f.status is Severity.FAIL for f in report.failures())
    assert all(f.status is Severity.WARN for f in report.warnings())


def test_a_healthy_host_reports_ok():
    report = doctor(probes=modern_host_probes())
    assert report.status is Severity.OK
    assert report.ok
    assert report.failures() == ()


# --- rendering -------------------------------------------------------------


def test_the_report_renders_to_text():
    report = doctor(probes=old_host_probes(), extra_engines=["bindcraft2"])
    text = render_report(report)
    assert "orthobinder environment doctor" in text
    assert "2.17" in text
    assert "network" in text
    assert "engines" in text
    assert "BindCraft2" in text
    assert "what to do" in text


def test_the_rendered_report_lists_the_actions():
    report = doctor(probes=old_host_probes())
    text = render_report(report)
    assert "->" in text
    assert "manylinux_2_28" in text


def test_print_report_writes_to_the_given_stream():
    import io

    report = doctor(probes=modern_host_probes())
    buffer = io.StringIO()
    print_report(report, stream=buffer)
    assert "orthobinder environment doctor" in buffer.getvalue()


def test_main_reports_a_broken_host_with_a_non_zero_exit():
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = main(["--no-network", "--no-gpu"])
    # The skipped checks are warnings, so the host is not "ok" and the
    # command must say so through its exit code.
    assert code == 1
    assert "orthobinder environment doctor" in buffer.getvalue()
