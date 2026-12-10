# Contributing

## Setup

```bash
uv venv
uv pip install -e ".[structure,dev]"
pytest -q
```

The suite runs without a GPU, without network access and without any design
engine installed. That is a hard requirement: a change that can only be tested
on a cluster is a change nobody can review.

## What a good change looks like

* **Tests use synthetic data.** No real target structures, sequences, PDB
  identifiers or campaign results in this repository, ever. Fixtures are built
  in the test itself.
* **No machine-specific assumptions.** No absolute paths, no interpreter paths,
  no hostnames. Engine locations come from the environment; see
  `orthobinder.engines.base.EngineConfig`.
* **Provenance is explicit.** A new metric declares where it comes from in
  `orthobinder.core.table.COLUMNS`. If it is the engine grading itself, say so.
* **Nothing executes by default.** Anything that spends GPU time is planned
  first and only run behind an explicit flag.
* **Deviations are documented.** If you intentionally differ from a reference
  implementation, say so in the docstring and say why.

## Adding an engine

1. Write `src/orthobinder/engines/<name>.py` implementing the `Adapter`
   protocol: `check`, `plan`, `parse`. The adapter builds inputs and an argv
   and reads output files. It never imports the engine and never runs it.
2. Register it in `orthobinder.engines.registry`.
3. Add its version pins and the upstream requirement you had to relax to
   `orthobinder.compat.pins`.
4. Add tests that assert on the argv, the environment and the input files the
   adapter builds, and on its parser fed synthetic output.

## Adding a metric

Model-free geometry belongs in `orthobinder.pipeline.score`; a rescoring output
belongs in the adapter that produces it. Either way, add a `Column` to the
schema with its provenance and, where it makes sense, its direction. The
ranking code uses the direction to catch weights that point the wrong way.

## Reporting a wrong number

If a metric disagrees with a reference implementation, that is a bug worth
reporting with the smallest structure that reproduces it - a synthetic one if
possible. Disagreements with the reference are usually deliberate and
documented; the ones that are not are the interesting ones.
