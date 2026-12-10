# Engines

An adapter never imports its engine. It builds input files and a command line,
and it parses the output directory. The package therefore imports on a machine
where none of the engines exist, and every adapter is testable by asserting on
the command it *would* have run.

## Supported

| Engine | Role | Backbone | Sequence | Multi-chain target | Target MSA | Upstream | Licence |
|---|---|---|---|---|---|---|---|
| `bindcraft-v1` | generator | yes | yes | no | no | [BindCraft](https://github.com/martinpacesa/BindCraft) | MIT |
| `bindcraft2` | generator | yes | yes | yes | no | [BindCraft2](https://github.com/PacesaLab/BindCraft2) | Apache-2.0 |
| `rfdiffusion1` | generator | yes | no | yes | no | [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) | BSD-3-Clause |
| `rfd4-proteina` | generator | yes | yes | yes | no | [RFD4-Proteina](https://github.com/nvidia/RFD4-Proteina) | Apache-2.0 |
| `proteinmpnn` | sequencer | no | yes | yes | no | [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | MIT |
| `boltz2` | rescorer | no | no | yes | yes | [Boltz](https://github.com/jwohlwend/boltz) | MIT |
| `esmfold2` | rescorer | no | no | yes | yes | [ESMFold2](https://github.com/biohub-esm/ESMFold2) | MIT |

A backbone-only generator needs a sequencing pass; `orthobinder sequence` runs
one over the backbones it produced.

## What each adapter needs

Every adapter reads its paths from the environment, so nothing about where an
engine lives is baked into the package. `orthobinder doctor` and
`orthobinder engines` report what is missing.

| Engine | Prefix | Required |
|---|---|---|
| `bindcraft-v1` | `ORTHOBINDER_BINDCRAFT_V1` | `PYTHON`, `ROOT`, `WEIGHTS`; `LIB` for the libfix directory |
| `bindcraft2` | `ORTHOBINDER_BINDCRAFT2` | `BINARY`, `ROOT`, `WEIGHTS` |
| `rfdiffusion1` | `ORTHOBINDER_RFDIFFUSION1` | `ROOT`, `PYTHON`, `WEIGHTS`; `RFD_ROOT` is derived from `<ROOT>/stock` when unambiguous |
| `rfd4-proteina` | `ORTHOBINDER_RFD4` | `PYTHON`, `ROOT`, `WEIGHTS`, `CACHE`; pass `generate_script` when it is not `<ROOT>/rfd4_generate.py` |
| `proteinmpnn` | `ORTHOBINDER_PROTEINMPNN` | `PYTHON`, `WEIGHTS`, `PYTHONPATH` pointing at a ColabDesign checkout |
| `boltz2` | `ORTHOBINDER_BOLTZ2` | `BINARY`, `CACHE` (the checkpoint directory, used twice) |
| `esmfold2` | `ORTHOBINDER_ESMFOLD2` | `PYTHON`, `WEIGHTS` (an offline Hugging Face cache) |

## Verified against a real installation

Six of the seven adapters have been executed on a shared cluster (CentOS 7,
glibc 2.17, A100), one GPU at a time: BindCraft v1, RFdiffusion1, ProteinMPNN,
RFD4-Proteina, Boltz-2 and ESMFold2. BindCraft2 has not.

## Known but unsupported on a legacy host

These are good engines somewhere else. The reasons are about packaging and
network reachability on a glibc 2.17 host, and the table exists so the same
investigation is not repeated once per campaign.

| Engine | Why not |
|---|---|
| `rfdiffusion3` | torch 2.13 ships only manylinux_2_28 wheels |
| `boltzgen` | torch 2.13+cu130 ships only manylinux_2_28 wheels |
| `boltz2-upstream` | the pinned upstream release needs the CUDA 13 stack |
| `chai1`, `protenix_v1`, `protenix_v2`, `rosettafold3`, `af3_jax` | CUDA 13 stack (nvidia-cublas 13.x) is not installable |
| `mosaic`, `ef2inv`, `esmc`, `gpnstar`, `enformer` | CUDA 13 stack |
| `atlasfold`, `openfold3`, `openfold3_ob0` | the weights live on huggingface.co, which the host cannot reach |
| `opendde`, `progen2` | depend on manylinux_2_28 wheels |
| `pxdesign` | installable, but the weights are on a third-party CDN and were never fetched |

The same list is available from the command line:

```bash
orthobinder engines
```
