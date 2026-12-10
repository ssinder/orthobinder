# orthobinder

**Generate with independent engines. Rescore with a model that did not design.
Rank what survives.**

A binder-design campaign usually fails in one of two ways: good designs are
thrown away by a gate that is too strict, or bad designs are promoted because
the engine that made them was also the model that scored them.

`orthobinder` is a pipeline framework built around a single rule - *never rank
on the opinion of the model that made the design* - and around the bookkeeping
needed to make that rule enforceable.

## The rule, in code

| Provenance | What it means | Weight in ranking |
|---|---|---|
| `generator` | the engine that made the design, scoring itself | tie-breaker only |
| `rescorer` | a different model, never involved in making the design | dominant |
| `geometry` | computed from coordinates, no network involved | substantial |
| `derived` | aggregation, conservation, ranking products | varies |

The ranking stage **refuses to run** on a table that has no independent
rescoring column with any value.

## What it drives

BindCraft v1, BindCraft2, RFdiffusion1, RFD4-Proteina, ProteinMPNN, Boltz-2 and
ESMFold2 - as adapters that build inputs and parse outputs, and never import an
engine. See [Engines](engines.md).

## Five minutes, no GPU

```bash
git clone https://github.com/ssinder/orthobinder
cd orthobinder
pip install -e ".[structure,dev]"
python examples/quickstart/demo.py --run-dir /tmp/quickstart
```

That runs the whole pipeline on synthetic data. See [Quickstart](quickstart.md).

## Where to go next

- [Methodology](methodology.md) - why the pipeline is built this way
- [Architecture](architecture.md) - modules, data contract, extension points
- [Engines](engines.md) - the adapters, what they need, and what cannot run on an old host
- [Running on SLURM](slurm.md) - the cluster pattern and the shipped job scripts
- [Measuring a campaign](bench.md) - yield per GPU hour, watchdog rules, exactness
- [Legacy HPC](compat-centos7.md) - glibc 2.17, no GitHub, no Hugging Face

## Honest status

- The scoring kernels are unit-tested and run without a GPU.
- Six of the seven engines have been executed against a real installation on a
  shared cluster; BindCraft2 has not.
- ipSAE is a confidence filter, not an energy. Nothing here predicts affinity,
  and nothing here has been validated against wet-lab data by this project.
