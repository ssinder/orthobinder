"""Tests for the pH interface-charge proxy.

`pdb2pqr` is not available in the test environment, so the protonation
step itself is exercised only through its error path.  Everything that
matters downstream - parsing the PQR, aggregating the charges over the
interface, and comparing two pH states - is pure and tested against
synthetic PQR text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orthobinder.core import ph


# A PQR line in the APBS layout pdb2pqr writes:
# record serial atomName resName chainID resSeq X Y Z charge radius
def _pqr_line(
    serial: int,
    atom: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    charge: float,
    radius: float = 1.8240,
) -> str:
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d} {atom:<4s} {resname:>3s} {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{charge:8.4f}{radius:7.4f}"
    )


def _write_pqr(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture()
def pqr_file(tmp_path: Path) -> Path:
    """Two residues of chain A and one of chain B, with real partial charges."""
    return _write_pqr(
        tmp_path / "protonated.pqr",
        [
            "REMARK  1 CREATED BY PDB2PQR",
            _pqr_line(1, "N", "ASP", "A", 5, (1.0, 2.0, 3.0), -0.4157),
            _pqr_line(2, "CA", "ASP", "A", 5, (2.5, 2.0, 3.0), 0.0337),
            _pqr_line(3, "C", "ASP", "A", 5, (3.0, 3.0, 3.0), 0.5973),
            _pqr_line(4, "O", "ASP", "A", 5, (3.0, 4.2, 3.0), -0.5679),
            _pqr_line(5, "N", "LYS", "A", 9, (10.0, 2.0, 3.0), -0.4157),
            _pqr_line(6, "CA", "LYS", "A", 9, (11.5, 2.0, 3.0), 0.0337),
            _pqr_line(7, "N", "GLY", "A", 12, (20.0, 2.0, 3.0), -0.4157),
            _pqr_line(8, "CA", "GLY", "A", 12, (21.5, 2.0, 3.0), 0.0337),
            _pqr_line(9, "N", "HIS", "B", 3, (30.0, 2.0, 3.0), -0.4157),
            _pqr_line(10, "CA", "HIS", "B", 3, (31.5, 2.0, 3.0), 0.0337),
            "TER",
            "END",
        ],
    )


def test_parse_pqr_charges_sums_atoms_per_residue(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)

    # ASP 5: -0.4157 + 0.0337 + 0.5973 - 0.5679
    assert charges[("A", 5, "ASP")] == pytest.approx(-0.3526, abs=1e-4)
    assert charges[("A", 9, "LYS")] == pytest.approx(-0.3820, abs=1e-4)
    assert charges[("A", 12, "GLY")] == pytest.approx(-0.3820, abs=1e-4)
    assert charges[("B", 3, "HIS")] == pytest.approx(-0.3820, abs=1e-4)


def test_parse_pqr_charges_reads_the_charge_not_the_radius(pqr_file: Path):
    """The radius follows the charge; reading the wrong column would make
    every residue charge positive and about 1.8."""
    charges = ph.parse_pqr_charges(pqr_file)

    assert charges[("A", 9, "LYS")] < 0.0
    assert all(abs(charge) < 2.0 for charge in charges.values())


def test_parse_pqr_charges_ignores_non_atom_records(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)

    assert ("", 0, "REMARK") not in charges
    assert all(chain in ("A", "B") for chain, _, _ in charges)


def test_parse_pqr_charges_handles_a_missing_chain_column(tmp_path: Path):
    path = _write_pqr(
        tmp_path / "nochain.pqr",
        [
            "ATOM 1 N ALA 1 1.000 2.000 3.000 -0.4000 1.8240",
            "ATOM 2 CA ALA 1 2.500 2.000 3.000 0.0340 1.9080",
        ],
    )

    charges = ph.parse_pqr_charges(path)

    assert charges[("", 1, "ALA")] == pytest.approx(-0.366, abs=1e-4)


def test_parse_pqr_charges_skips_garbage_lines(tmp_path: Path):
    path = _write_pqr(
        tmp_path / "mixed.pqr",
        [
            "this is not a pqr record",
            "ATOM 1 N ALA A 1 1.000 2.000 3.000 -0.4000 1.8240",
            "ATOM not a number ALA A 1 1.0 2.0 3.0 0.0 1.8",
        ],
    )

    charges = ph.parse_pqr_charges(path)

    assert list(charges) == [("A", 1, "ALA")]


def test_summarize_interface_charges_keeps_only_ionizable_residues(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)
    residues = [
        ("A", 5, "ASP"),
        ("A", 9, "LYS"),
        ("A", 12, "GLY"),
        ("B", 3, "HIS"),
    ]

    summary = ph.summarize_interface_charges(charges, residues, ph=7.0)

    # GLY is not ionizable and is dropped.
    assert summary.n_interface_ionizable == 3
    assert set(summary.per_residue_charge) == {"A:5:ASP", "A:9:LYS", "B:3:HIS"}


def test_summarize_interface_charges_totals(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)
    residues = [("A", 5, "ASP"), ("A", 9, "LYS"), ("B", 3, "HIS")]

    summary = ph.summarize_interface_charges(charges, residues, ph=7.0)

    negatives = [q for q in summary.per_residue_charge.values() if q < 0]
    positives = [q for q in summary.per_residue_charge.values() if q > 0]
    assert negatives and not positives
    assert summary.negative_charge == pytest.approx(sum(negatives), abs=1e-6)
    assert summary.positive_charge == pytest.approx(0.0)
    assert summary.net_charge == pytest.approx(
        summary.positive_charge + summary.negative_charge
    )
    assert summary.pH == 7.0


def test_summarize_interface_charges_counts_buried_ionizable(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)
    residues = [("A", 5, "ASP"), ("A", 9, "LYS"), ("B", 3, "HIS")]

    summary = ph.summarize_interface_charges(
        charges, residues, ph=7.0, buried=[("A", 9)]
    )

    assert summary.buried_ionizable == 1


def test_summarize_interface_charges_with_nothing_at_the_interface(pqr_file: Path):
    charges = ph.parse_pqr_charges(pqr_file)

    summary = ph.summarize_interface_charges(charges, [], ph=7.0)

    assert summary.n_interface_ionizable == 0
    assert summary.net_charge == 0.0
    assert summary.per_residue_charge == {}


def _state(ph_value: float, charges: dict[str, float]) -> ph.PhInterface:
    return ph.PhInterface(
        pH=ph_value,
        n_interface_ionizable=len(charges),
        net_charge=round(sum(charges.values()), 2),
        per_residue_charge=charges,
        positive_charge=round(sum(q for q in charges.values() if q > 0), 2),
        negative_charge=round(sum(q for q in charges.values() if q < 0), 2),
        buried_ionizable=0,
    )


def test_compare_interface_states_finds_the_changed_residues():
    state_a = _state(5.0, {"A:5:ASP": -1.0, "A:9:LYS": 1.0})
    state_b = _state(9.0, {"A:5:ASP": -1.0, "A:9:LYS": 0.0})

    delta = ph.compare_interface_states(state_a, state_b)

    assert delta.d_net_charge == pytest.approx(1.0)
    assert delta.n_charged_residues_changed == 1
    assert delta.changed_residues == (("A:9:LYS", 1.0, 0.0),)


def test_compare_interface_states_returns_changed_residues_sorted():
    state_a = _state(5.0, {"B:2:GLU": 0.0, "A:9:LYS": 1.0, "A:5:ASP": -1.0})
    state_b = _state(9.0, {"B:2:GLU": -1.0, "A:9:LYS": 0.0, "A:5:ASP": -1.0})

    delta = ph.compare_interface_states(state_a, state_b)

    keys = [key for key, _, _ in delta.changed_residues]
    assert keys == sorted(keys)
    assert delta.n_charged_residues_changed == 2


def test_compare_interface_states_is_deterministic():
    """The reference returned the changed residues in set order, which
    differs between runs; this must not."""
    state_a = _state(5.0, {"A:1:ASP": 0.0, "A:2:GLU": 0.0, "A:3:LYS": 0.0})
    state_b = _state(9.0, {"A:1:ASP": -1.0, "A:2:GLU": -1.0, "A:3:LYS": -1.0})

    first = ph.compare_interface_states(state_a, state_b)
    second = ph.compare_interface_states(state_a, state_b)

    assert first.changed_residues == second.changed_residues
    assert [key for key, _, _ in first.changed_residues] == [
        "A:1:ASP",
        "A:2:GLU",
        "A:3:LYS",
    ]


def test_compare_interface_states_ignores_small_changes():
    state_a = _state(5.0, {"A:5:ASP": -1.0})
    state_b = _state(9.0, {"A:5:ASP": -0.6})

    delta = ph.compare_interface_states(state_a, state_b)

    assert delta.n_charged_residues_changed == 0
    assert delta.changed_residues == ()


def test_ph_sensitivity_as_dict_has_the_pipeline_column_names():
    state_a = _state(5.0, {"A:5:ASP": -1.0})
    state_b = _state(9.0, {"A:5:ASP": 0.0})
    sensitivity = ph.PhSensitivity(
        ph_a=5.0,
        ph_b=9.0,
        state_a=state_a,
        state_b=state_b,
        delta=ph.compare_interface_states(state_a, state_b),
    )

    payload = sensitivity.as_dict()

    assert "pH5" in payload
    assert "pH9" in payload
    assert payload["d_net_charge"] == pytest.approx(1.0)
    assert payload["n_charged_residues_changed"] == 1
    assert payload["changed_residues"] == {"A:5:ASP": (-1.0, 0.0)}


def test_protonate_fails_with_a_clear_error_when_the_tool_is_missing(tmp_path: Path):
    """No pdb2pqr in this environment: the error must say so and say what
    to do about it."""
    with pytest.raises(ph.Pdb2PqrNotAvailableError) as excinfo:
        ph.protonate(tmp_path / "in.pdb", 7.0, interpreter="/nonexistent/python")

    message = str(excinfo.value)
    assert "pdb2pqr" in message
    assert "/nonexistent/python" in message
    assert ph.PDB2PQR_ENV_VAR in message


def test_protonate_fails_when_the_interpreter_cannot_import_pdb2pqr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An interpreter that exists but has no pdb2pqr must fail with an
    actionable message rather than a traceback.

    The probe is patched rather than relying on the ambient interpreter: on a
    host where pdb2pqr *is* installed this test would otherwise run the real
    tool and fail for an unrelated reason.
    """
    import sys

    monkeypatch.setattr(ph, "_probe", lambda interpreter: False)

    with pytest.raises(ph.Pdb2PqrNotAvailableError) as excinfo:
        ph.protonate(tmp_path / "in.pdb", 7.0, interpreter=sys.executable)

    message = str(excinfo.value)
    assert "pdb2pqr" in message
    assert ph.PDB2PQR_ENV_VAR in message


def test_pdb2pqr_available_is_false_for_a_missing_interpreter():
    assert ph.pdb2pqr_available(interpreter="/nonexistent/python") is False


def test_the_interpreter_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(ph.PDB2PQR_ENV_VAR, "/nonexistent/python")

    assert ph.pdb2pqr_available() is False
    with pytest.raises(ph.Pdb2PqrNotAvailableError):
        ph.protonate("in.pdb", 7.0)


# --- interface analysis (needs biotite for the structure) ---------------

biotite = pytest.importorskip("biotite")


def _atom(serial: int, name: str, resname: str, chain: str, resnum: int, xyz, element: str) -> str:
    x, y, z = xyz
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain}{resnum:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _chain(sequence: str, chain: str, serial_start: int, x0: float, y0: float) -> list[str]:
    names = {
        "A": "ALA",
        "G": "GLY",
        "S": "SER",
        "D": "ASP",
        "E": "GLU",
        "K": "LYS",
    }
    lines: list[str] = []
    serial = serial_start
    for index, letter in enumerate(sequence):
        resname = names[letter]
        x = x0 + 10.0 * index
        lines += [
            _atom(serial, "N", resname, chain, index + 1, (x, y0, 0.0), "N"),
            _atom(serial + 1, "CA", resname, chain, index + 1, (x + 1.5, y0, 0.0), "C"),
            _atom(serial + 2, "C", resname, chain, index + 1, (x + 2.5, y0 + 1.0, 0.0), "C"),
            _atom(serial + 3, "O", resname, chain, index + 1, (x + 2.5, y0 + 2.2, 0.0), "O"),
        ]
        serial += 4
        if letter != "G":
            lines.append(
                _atom(serial, "CB", resname, chain, index + 1, (x + 1.5, y0 - 1.5, 0.5), "C")
            )
            serial += 1
    return lines


@pytest.fixture()
def complex_pdb(tmp_path: Path) -> Path:
    """Target chain A (with an ASP) and binder chain B (with a GLU), in
    contact: the ASP faces the binder's first residue, the GLU its second.
    """
    lines: list[str] = []
    target = _chain("DAG", "A", 1, 0.0, 0.0)
    lines += target
    binder = _chain("GE", "B", len(target) + 1, 0.0, 4.0)
    lines += binder
    lines.append("END")
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_analyze_interface_at_ph_uses_the_cache_and_finds_the_interface(
    complex_pdb: Path,
):
    """The charges come from the cache, so no pdb2pqr run is needed."""
    cache = {
        7.0: {
            ("A", 1, "ASP"): -1.0,
            ("B", 2, "GLU"): -1.0,
        }
    }

    summary = ph.analyze_interface_at_ph(
        complex_pdb, 7.0, binder_chains=["B"], target_chains=["A"], ph_cache=cache
    )

    assert summary.pH == 7.0
    assert summary.n_interface_ionizable >= 1
    assert summary.net_charge == pytest.approx(summary.positive_charge + summary.negative_charge)


def test_analyze_interface_at_ph_rejects_a_missing_chain(complex_pdb: Path):
    cache = {7.0: {}}

    with pytest.raises(KeyError):
        ph.analyze_interface_at_ph(
            complex_pdb, 7.0, binder_chains=["Z"], target_chains=["A"], ph_cache=cache
        )


def test_ph_sensitivity_compares_two_states_from_the_cache(complex_pdb: Path):
    """Both pH states are supplied through the cache, so no pdb2pqr run."""
    cache = {
        5.0: {("A", 1, "ASP"): -1.0, ("B", 2, "GLU"): -1.0},
        9.0: {("A", 1, "ASP"): 0.0, ("B", 2, "GLU"): -1.0},
    }

    sensitivity = ph.ph_sensitivity(
        complex_pdb,
        5.0,
        9.0,
        binder_chains=["B"],
        target_chains=["A"],
        ph_cache=cache,
    )

    assert sensitivity.ph_a == 5.0
    assert sensitivity.ph_b == 9.0
    assert sensitivity.state_a.pH == 5.0
    assert sensitivity.state_b.pH == 9.0
    assert sensitivity.delta.d_net_charge == pytest.approx(1.0)
    keys = [key for key, _, _ in sensitivity.delta.changed_residues]
    assert keys == sorted(keys)
    assert sensitivity.delta.n_charged_residues_changed == len(keys)
