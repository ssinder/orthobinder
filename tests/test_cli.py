"""Tests for the command-line surface."""

from __future__ import annotations

import pytest

from orthobinder.cli import build_parser, main


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for command in ("init", "prep", "engines", "doctor", "status"):
        assert command in out


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "orthobinder" in capsys.readouterr().out


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        main([])


def test_init_then_prep_then_status(tmp_path, capsys):
    target = tmp_path / "target.pdb"
    lines = []
    serial = 1
    for i in range(3):
        for j, (name, element) in enumerate([("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]):
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} ALA A{i + 1:4d}    "
                f"{3.8 * i + j:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2s}"
            )
            serial += 1
    lines.append("END")
    target.write_text("\n".join(lines) + "\n")

    assert main(["init", str(tmp_path / "run"), "--target", str(target), "--name", "demo",
                 "--hotspots", "A:2", "--lengths", "60,80"]) == 0
    assert main(["prep", str(tmp_path / "run")]) == 0
    assert main(["status", str(tmp_path / "run")]) == 0
    out = capsys.readouterr().out
    assert "created run demo" in out
    assert "cleaned target" in out
    assert "no designs table yet" in out


def test_parser_defaults_are_sane():
    parser = build_parser()
    args = parser.parse_args(["init", "r", "--target", "t.pdb", "--name", "n"])
    assert args.chains == "A"
    assert args.binder_chains == "B"
    assert args.seeds == "1"
    assert args.ph is None
