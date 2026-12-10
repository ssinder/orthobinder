# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Offline quickstart that runs the whole pipeline on synthetic data
  (`examples/quickstart/demo.py`).
- `orthobinder bench`: yield per GPU hour, paired A/B with bootstrap intervals,
  watchdog rule calibration, bit-exact comparison.
- `orthobinder check`: self-check of an exported submission.
- `orthobinder policy`: show and set the ranking policy stored in `run.yaml`.
- `orthobinder sequence`: sequence design for backbones from a backbone-only
  engine.
- SLURM backend (`--backend slurm`), dry run by default.
- `scripts/engines/rfd4_generate.py`: compatibility shims that let RFD4-Proteina
  run on a host whose newest usable torch is older than upstream requires.

### Notes

- The ranking stage refuses to rank a table without independent rescoring
  unless explicitly overridden.
- Engines are adapters: the package plans and parses, it never imports an
  engine.
