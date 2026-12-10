# orthobinder

[![ci](https://github.com/ssinder/orthobinder/actions/workflows/ci.yml/badge.svg)](https://github.com/ssinder/orthobinder/actions/workflows/ci.yml)

**Generate with independent engines. Rescore with a model that did not design. Rank what survives.**

A binder-design campaign usually fails in one of two ways: good designs are thrown
away by a gate that is too strict, or bad designs are promoted because the engine
that made them was also the model that scored them. `orthobinder` is a pipeline
framework built around a single rule - *never rank on the opinion of the model
that made the design* - and around the bookkeeping needed to make that rule
enforceable.

It drives the engines you already have (BindCraft, BindCraft2, RFdiffusion,
RFD4-Proteina, ProteinMPNN, Boltz-2, ESMFold2), keeps every candidate they
produce, rescores each one with a model that never saw the design process, adds
geometry that no neural network can bias, deduplicates by fold rather than only
by sequence, and writes a shortlist whose provenance is recorded column by
column.

## Why

| Provenance | What it means | Weight in ranking |
|---|---|---|
| `generator` | the engine that made the design, scoring itself | tie-breaker only |
| `rescorer` | a different model, never involved in making the design | dominant |
| `geometry` | computed from coordinates, no network involved | substantial |
| `derived` | aggregation, conservation, ranking products | varies |

The ranking stage **refuses to run** on a table that has no independent
rescoring column with any value. That default is the point of the package;
`--allow-self-reported` exists for early exploration and says so in the output.

The full argument is in [docs/methodology.md](docs/methodology.md).

## Five minutes, no GPU

```bash
python examples/quickstart/demo.py --run-dir /tmp/quickstart
```

Runs the whole pipeline on synthetic data: no GPU, no network, no engine
installed. See [examples/quickstart](examples/quickstart/README.md).

## Install

```bash
pip install orthobinder                 # core: geometry, ipSAE, tables, ranking
pip install 'orthobinder[structure]'    # + biotite for structure handling
```

The core imports with nothing but numpy, so a login node with no GPU and no
model weights can still read a table and rank it.

## Quickstart

```bash
# 1. describe the campaign
orthobinder init runs/demo --target target.pdb --name demo \
    --chains A --hotspots A:56,A:45 --lengths 65,100

# 2. clean the target and record its real residue numbering
orthobinder prep runs/demo

# 3. is this machine able to run the engines?
orthobinder doctor
orthobinder engines

# 4. design. This prints the exact commands and starts nothing.
orthobinder design runs/demo --engine bindcraft-v1 --num-designs 50
orthobinder design runs/demo --engine rfdiffusion1 --num-designs 200 --execute

# 5. collect every candidate, including the ones the engine rejected
orthobinder collect runs/demo

# 6. rescore with a model that did not design, several seeds
orthobinder rescore runs/demo --model boltz2 --seeds 1,2,3 --execute
orthobinder merge runs/demo --model boltz2

# 7. add model-free interface geometry
orthobinder score runs/demo

# 8. optional: multi-target conservation and the pH proxy
orthobinder multitarget runs/demo --ph-a 5.0 --ph-b 9.0

# 9. rank, export and verify
orthobinder rank runs/demo --top 20 --fold-rmsd 2.0
orthobinder export runs/demo
orthobinder check runs/demo/submit
```

Every command that spends GPU time is a **dry run by default**; `--execute` is
required to start anything.

On a cluster, plan on the login node and run one command per SLURM job - see
[docs/slurm.md](docs/slurm.md) and the scripts in `scripts/slurm/`.

## What a run looks like

```
runs/demo/
|-- run.yaml              the configuration, machine-read and versioned
|-- target/               cleaned target, variants, recorded facts
|-- design/<engine>/      raw generator output, never modified
|-- rescore/<model>/      raw rescorer output, never touches the generator
|-- tables/               designs.csv, ranked.csv
|-- submit/               ranked.csv, submission.fasta, structures, scoring config
`-- logs/                 one log per job
```

Generator output is immutable and rescoring writes its own tables, so a design
can be re-scored with another model without re-running the expensive part.

## Engines

| Engine | Role | Notes |
|---|---|---|
| BindCraft v1 | generator | backbone and sequence; the full candidate pool is kept, including its own rejects |
| BindCraft2 | generator | campaign JSON; forced targeting is disabled on purpose |
| RFdiffusion1 | generator | backbone only, so a sequencing pass is required |
| RFD4-Proteina | generator | multi-chain targets; binder is the longest non-target chain |
| ProteinMPNN | sequencer | target chains fixed, binder designed |
| Boltz-2 | rescorer | independent cross-model rescoring |
| ESMFold2 | rescorer | independent rescoring, offline weights |

An adapter never imports its engine: it builds input files and a command line,
and it parses the output directory. The package therefore imports on a machine
where none of the engines exist, and every adapter is testable by asserting on
the command it *would* have run.

`orthobinder engines` also prints the engines that are known but documented as
unsupported on a legacy host, each with its one-line reason. That table is a
feature: it stops the same investigation from being repeated once per campaign.

## Old clusters

This framework was designed against a CentOS 7 host with glibc 2.17, GCC 4.8.5,
no access to github.com, huggingface.co or bioconda, and three shared A100s.
That combination rules out every `manylinux_2_28` wheel and therefore most of
the current generation of engines. The version pins that make the supported set
work, the compatibility patches they need, and the engines that simply cannot be
installed are written up in
[docs/compat-centos7.md](docs/compat-centos7.md).

`orthobinder doctor` checks the machine you are actually on: glibc, Python, GPU
visibility, which package and model hosts are reachable, and what each engine is
missing - with an action for every finding.

## Decisions worth knowing about

* **Worst seed wins.** The primary ranking key is a worst-case ipSAE, not a
  mean: if the real evaluation runs one seed, a design that scores 0.8, 0.8, 0.3
  is a coin flip.
* **ipSAE, per chain pair.** Interface confidence is taken per chain pair, so a
  binder against a trimer is not diluted by the chains it does not touch.
* **Deduplicate by fold, not only by sequence.** Sequence models produce many
  sequences for one backbone; fold-level comparison is deliberately conservative
  and prefers under-merging to wrong-merging.
* **Missing values are neutral, not zero.** A metric that was never computed
  must not punish a design.
* **Weights are checked against metric direction.** A positive weight on a
  metric where lower is better is caught before it can silently invert a ranking.
* **pH is a proxy.** Structure predictors do not model pH. The pH term is an
  interface-charge shift, in two modes (`minimise` for a pH-independent binder,
  `target` for a pH switch), and it is never presented as affinity.
* **Nothing runs by default, nothing retries, and jobs are stopped with
  SIGTERM.** A silent retry loop on a shared cluster is how a campaign loses a
  week.

## Status and honest limitations

* The scoring kernels - geometry, ipSAE, interface metrics, deduplication,
  ranking - are unit-tested and run without a GPU.
* **No engine has been executed by this project.** The adapters were written
  from a working research pipeline and are tested on the commands, environment
  and input files they build and on parsers fed synthetic output. Expect to
  adjust paths and flags on first contact with a real installation.
* ipSAE is a confidence filter, not an energy. Nothing here predicts affinity,
  and nothing here has been validated against wet-lab data by this project.
* Backbone-only designs are flagged, not silently compared with all-atom ones.

## Documentation

* [docs/methodology.md](docs/methodology.md) - why the pipeline is built this way
* [docs/architecture.md](docs/architecture.md) - modules, data contract, extension points
* [docs/bench.md](docs/bench.md) - measuring a campaign: yield, watchdog rules, exactness
* [docs/compat-centos7.md](docs/compat-centos7.md) - running on a legacy HPC
* [docs/slurm.md](docs/slurm.md) - the SLURM pattern and the shipped job scripts
* [CONTRIBUTING.md](CONTRIBUTING.md) - how to add an engine or a metric

## Development

```bash
uv venv
uv pip install -e '.[structure,dev]'
pytest -q
ruff check src tests
```

The suite needs no GPU, no network and no engine. Keep it that way: a change
that can only be tested on a cluster is a change nobody can review.

## License

Apache-2.0. See [LICENSE](LICENSE).
