# Running protein design engines on CentOS 7

This document is the write-up of several weeks spent making binder-design
engines run on a cluster that runs CentOS 7. Almost none of it is published
anywhere else, because the usual advice assumes a current base image.

The short version: **CentOS 7 ships glibc 2.17, and a large part of the
current Python scientific stack no longer ships wheels for it.** Everything
below follows from that one fact.

The pins below are also available as data:

```python
from orthobinder.compat import PIN_MATRIX, doctor, get_engine_pin

get_engine_pin("bindcraft2").packages  # every pin, with the reason for it
doctor()                                # check the host you are on
```

See [the pin matrix](#3-the-pin-matrix) below.

---

## 1. Why `manylinux_2_28` wheels cannot run here

A Linux wheel is not a generic binary. It declares the oldest C library it
needs, and the declaration lives in the wheel's filename tag:

| Tag | Needs | Usable on CentOS 7 (glibc 2.17)? |
|---|---|---|
| `manylinux1`, `manylinux2010`, `manylinux2014` | glibc 2.5 / 2.12 / 2.17 | yes |
| `manylinux_2_28` | glibc 2.28 | **no** |

CentOS 7.9 ships **glibc 2.17**. A wheel tagged `manylinux_2_28` links
against symbols that do not exist in 2.17, so the dynamic loader refuses it
at import time. The error is usually blunt:

```
ImportError: /path/to/lib/jaxlib.so: version 'GLIBC_2.28' not found
```

or, when the package is resolved by a solver rather than imported:

```
jaxlib 0.11.0 would require __glibc >= 2.28
```

### Why pip cannot rescue you

When no compatible wheel exists, pip falls back to the source distribution and
tries to compile it. On CentOS 7 the system compiler is **GCC 4.8.5**, from
2015. It defaults to the GNU C++98 standard and has no support for C++17,
which is what modern PyTorch, JAX and their C++ extensions are written in.
The build ends with:

```
C++ Compiler does not support -std=c++17
```

So the fallback does not produce a slower build of the same thing. It
produces no build at all. And because the failure happens *after* the
resolver has already decided what to install, you often get a partially
populated environment and a wall of unrelated messages.

### The three things that do not help

These are tried first by everyone, and none of them work:

- **`pip install --only-binary` / `--no-binary` flags.** They change which
  artifact pip picks, not whether an artifact exists. There is no
  `manylinux_2_17` build of jaxlib 0.11.
- **`pip install` with an older pip, or `--index-url` pointing at a
  different mirror.** The tag is a property of the artifact, not of the index.
  A mirror of PyPI mirrors the same wheels.
- **Building in a container and copying the result out.** The binary still
  links against glibc 2.28. A container image that starts from a modern base
  will not run on the old host either, unless the host is also modern.

### What does work

Downgrade to the newest release that still ships a `manylinux2014` (or older)
wheel, and pin the whole family together. The pinning has to be a family,
not a single package: `jaxlib`, `jax-cuda12-plugin` and `jax-cuda12-pjrt`
must all be the same version, and the CUDA runtime must match what that
version's XLA was compiled against.

---

## 2. The rule of thumb

> **CUDA-12-era stacks work. CUDA-13-era stacks do not.**

This holds across the whole engine catalogue, and it is a useful first filter
before you start reading release notes:

- The CUDA 12 runtime wheels (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`,
  and the rest of the `nvidia-*-cu12` family) are still published as
  `manylinux2014` or `linux_x86_64`.
- The CUDA 13 runtime wheels (`nvidia-cublas-cu13` and friends) are
  `manylinux_2_28`.

So a stack built around **torch 2.4 - 2.6 with a CUDA 12.x build**, or
**jax 0.4.x - 0.5.3 with a CUDA 12 plugin**, installs on glibc 2.17. A stack
that wants **torch 2.13 / cu130**, or **jax 0.11**, does not.

Two corollaries worth keeping in mind:

- **"torch 2.x" is not a pin.** The useful boundary is around torch 2.7,
  where the manylinux tag moved up. Pin the exact version, and pin the CUDA
  build with it.
- **The newest release is not the working release.** Working backwards from
  "newest" to "newest that installs" is the entire job.

---

## 3. The pin matrix

The matrix below is the practical summary. The same data is available
programmatically as `orthobinder.compat.PIN_MATRIX`, with a reason string
attached to every engine and every individual package pin.

### BindCraft v1

- **Python** 3.10
- **Pins**: `jax`/`jaxlib` 0.5.3, `numpy` 1.26.4, `dm-haiku` 0.0.17,
  PyRosetta from conda-forge
- **Relaxed**: the jax release is pinned down; jax 0.6+ is compiled against
  cuDNN 9.8, whose wheels are `manylinux_2_28`
- **Weights**: AlphaFold2 parameters (models 1-5 plus multimer v3),
  ProteinMPNN weights
- **Two host packages that are not pip packages**: `ffmpeg` and
  `libgfortran.so.5` must both be present. Without `ffmpeg` a finished
  trajectory is silently discarded at packaging time; without
  `libgfortran.so.5` the PyRosetta interface score crashes the process.
  Both failures happen *after* the expensive design step, so from the outside
  they look like "ran for hours, produced nothing".

### BindCraft2

The engine whose upstream requirements are the most obviously incompatible
with an old host, and the one where the downgrade is a complete family.

- **Python** 3.12
- **Upstream wants**: `jax >= 0.11, < 0.12`; `jaxlib 0.11.0` requires
  `__glibc >= 2.28` and cannot be installed here
- **Install instead**: `jax`, `jaxlib`, `jax-cuda12-plugin`,
  `jax-cuda12-pjrt` all at **0.5.3** (these are `manylinux2014`), plus
  `nvidia-cudnn-cu12` **9.5.0.50**
- **Why cuDNN 9.5 and not 9.8**: 9.8+ is published only as
  `manylinux_2_28`, and the XLA inside jaxlib 0.6/0.7 is compiled against
  cuDNN 9.8. Pairing a newer cuDNN with jaxlib 0.5.3 produces a startup
  error that says so directly:
  ```
  Loaded runtime CuDNN library: 9.5.0 but source was compiled with: 9.8.0
  ```
- **Other pins**: `numpy` 1.26.4, `scipy` 1.15.2, `ml_dtypes` 0.5.1
  (0.5.3+ is `manylinux_2_27/28` only), `biotite` 1.4.0, `contourpy`
  1.3.2, `matplotlib` 3.9.4, `dm-haiku` 0.0.16, `optax` 0.2.8, `chex`
  0.1.90
- **Install the engine with `--no-deps`**: otherwise pip resolves the
  declared `jax >= 0.11` and drags jaxlib back to a `manylinux_2_28` wheel
- **Weights**: AlphaFold2 parameters (~5.3 GB)

#### The `Bio` trap

```bash
pip install Bio        # WRONG
pip install biopython  # right
```

PyPI has an unrelated legacy package literally named `Bio`. Its dependency
chain pulls in pandas, which then needs a source build, which then fails on
GCC 4.8.5 with `C++ Compiler does not support -std=c++17`. The error points
at a C++ compiler, which sends you looking for a compiler problem rather than
a package-name problem.

#### Thread limits

The XLA CPU thread pool sizes itself from the visible core count. On a
128-core node a single process can spawn around 392 threads, which runs into
the cgroup pids limit and fails with `pthread_create ... EAGAIN`. Limiting
the process to roughly 16 cores with `taskset` brings the thread count down
to a workable number.

### RFdiffusion1

- **Python** 3.11
- **Pins**: `torch` 2.4.0+cu121 (2.4.0 is the newest release whose PyPI
  wheel is `manylinux1`), `dgl` 2.4.0+cu124, `triton` 3.0.0
- **Install with `--no-deps` from a lock file**, then add the CUDA runtime
  by hand: `nvidia-cudnn-cu12` 9.1.0.70, `nvidia-cublas-cu12` 12.1.3.1.
  Without them the import fails with `ImportError: libcudnn.so.9`, which
  reads like a broken install rather than a missing runtime package.
- **Weights**: **both** `Base_ckpt.pt` and `Complex_base_ckpt.pt`
  (~484 MB each). `load_checkpoint` raises `FileNotFoundError` if only one
  is present.

### RFD4-Proteina

- **Python** 3.12
- **Upstream wants**: `torch >= 2.11`. Those wheels are `manylinux_2_28`
  only.
- **Install instead**: `torch` **2.6.0+cu124**
- **Other pins**: `numpy` 2.2.6 (the last numpy with `manylinux2014`
  wheels; numpy 2.5 has only an sdist that itself wants numpy >= 2.1),
  `biotite` **2.0.0** (required exactly by atomworks), `pyarrow` 17.0.0
- **Weights**: RFD4-Proteina weights from Hugging Face

Downgrading torch from 2.11 to 2.6 costs four API differences, which are
patched at startup. See [the four patches](#4-the-four-rfd4-patches).

### ProteinMPNN

- **Python** 3.10, sharing the BindCraft environment
- **Pins**: `torch` 2.5.1+cu124, `numpy` 1.26.4, `biopython` 1.84
- **Weights**: ProteinMPNN weights, soluble model set (`v_48_020.pkl`)

### Boltz-2

- **Python** 3.10
- **Pins**: `torch` **2.5.1+cu124**, `numpy` **1.26.4**, `biopython` 1.84
- **numpy must stay below 2.0.** This is a hard upstream requirement of
  Boltz-2 (`numpy >= 1.26, < 2.0`), not a workaround, and the same
  environment's OpenMM and numba also want the 1.x line. Do not upgrade it.
- **Relaxed**: the CUDA-13 build of the engine bundle (torch 2.13+cu130)
  cannot be installed here; the CUDA-12.4 build runs.
- **Weights**: Boltz-2 checkpoint (affinity + confidence, ~5.8 GB)

### ESMFold2

- **Python** 3.10
- **Upstream wants**: torch 2.13+cu130 on Python 3.12. Neither installs here.
- **Install instead**: `torch` **2.5.1+cu124**, `transformers` 4.57.6,
  `esm` 3.3.0, `numpy` 1.26.4
- **Do not install** `flash-attn` or `transformer_engine`. Upstream
  supports a pure PyTorch path, and that is the path that runs here.
- **Weights**: ESMFold2 weights, pre-seeded into a local Hugging Face cache

---

## 4. The four RFD4 patches

Downgrading torch to 2.6.0 and biotite to 2.0.0 breaks four call sites in
RFD4-Proteina and its `atomworks` dependency. All four patches are applied
at process start, before the engine's entry point is imported. Each is
described here precisely enough to re-apply from scratch.

The imports involved:

```python
import torch
from torch.fx.experimental import symbolic_shapes
import atomworks.io.utils.io_utils as aw_io
import biotite.structure as bs
import biotite.structure.atoms as bsa
```

### Patch 1 — `has_static_value`

**Missing**: `torch.fx.experimental.symbolic_shapes.has_static_value`.

**Why it is safe to fake**: it is only called from the optional cuEq
acceleration path, which is not installed. The upstream semantics are "is
this shape value a compile-time constant", and for the integer shapes that
reach it, `isinstance(v, int) and not isinstance(v, bool)` is the correct
answer.

```python
if not hasattr(symbolic_shapes, "has_static_value"):
    def has_static_value(v, *args, **kwargs):
        return isinstance(v, int) and not isinstance(v, bool)

    symbolic_shapes.has_static_value = has_static_value
```

### Patch 2 — `torch.optim.Muon`

**Missing**: `torch.optim.Muon`, which needs torch >= 2.9.

**Why it is safe to fake**: this environment is inference-only. The
optimizer is never instantiated, so a stub that raises a clear error on
construction is strictly better than a missing attribute, which would raise
an unhelpful `AttributeError` from deep inside a training loop.

```python
if not hasattr(torch.optim, "Muon"):
    class _MuonStub(torch.optim.Optimizer):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch.optim.Muon requires torch>=2.9; "
                               "this environment is inference-only")

        def step(self, closure=None):
            raise RuntimeError("not implemented")

    torch.optim.Muon = _MuonStub
```

### Patch 3 — `to_cif_string`

**Missing**: `atomworks.io.utils.io_utils.to_cif_string`.

**What it does**: newer atomworks writes mmCIF through a single entry point.
The older API is `to_cif_file(structure, path, file_type="cif", config=...)`,
which returns the serialised text when no path is given. The shim below
adapts the old call to the new name; the *old* name is kept working by
atomworks itself.

```python
if not hasattr(aw_io, "to_cif_string"):
    def _to_cif_string(structure, dest=None, *, config=None, **kwargs):
        return aw_io.to_cif_file(structure, None, file_type="cif", config=config)

    aw_io.to_cif_string = _to_cif_string
```

### Patch 4 — biotite 2.0 structure API changes

This is one patch with two parts, because biotite 2.0 changed two functions
that RFD4-Proteina still calls the 1.x way.

#### 4a — `connect_via_residue_names` became a module-level function

In biotite 1.x it was a method on `BondList` (and reachable on
`AtomArray`). In biotite 2.0 it is a free function in
`biotite.structure`. Code written for 1.x calls
`atoms.connect_via_residue_names(...)` and gets an `AttributeError`.

The fix re-adds a method that forwards to the module-level function:

```python
if not hasattr(bs.BondList, "connect_via_residue_names"):
    def _connect_via_residue_names(self, atoms, inter_residue=True, **kwargs):
        return bs.connect_via_residue_names(atoms, inter_residue=inter_residue)

    bs.BondList.connect_via_residue_names = _connect_via_residue_names

if not hasattr(bs.bonds, "connect_via_residue_names"):
    bs.bonds.connect_via_residue_names = bs.connect_via_residue_names
```

#### 4b — `superimpose` changed its return signature

In biotite 1.x, `superimpose` returned **two** values: the aligned
coordinates *and* the transform. In biotite 2.0 it returns **only** the
transform, and the caller is expected to apply it. Code written for 1.x
unpacks two values and raises `ValueError: not enough values to unpack`.

The shim restores the 1.x return value while leaving the 2.0 function
itself in place:

```python
_orig_superimpose = bs.superimpose

def _superimpose(fixed, mobile, atom_mask=None, **kwargs):
    transform = _orig_superimpose(fixed=fixed, mobile=mobile,
                                  atom_mask=atom_mask, **kwargs)
    coords = mobile.coord if hasattr(mobile, "coord") else mobile
    return transform.apply(coords), transform

bs.superimpose = _superimpose
bsa.superimpose = _superimpose
```

Both `biotite.structure` and `biotite.structure.atoms` need the patch,
because upstream code imports the name from either.

### Two extra runtime shims

These are not part of the four version differences, but without them the
engine still fails:

**`torch.compile` must not use `fullgraph=True`.** torch 2.6's dynamo
cannot trace the `tuple[Linear, ...]` annotations used in the newer code
and raises outright when `fullgraph=True`. Forcing `fullgraph=False`
lets unsupported fragments fall back to eager execution, which is slower but
numerically identical.

```python
_orig_compile = torch.compile

def _compile(fn=None, **kwargs):
    kwargs["fullgraph"] = False
    if fn is None:
        return lambda f: _orig_compile(f, **kwargs)
    return _orig_compile(fn, **kwargs)

torch.compile = _compile
```

**`apply_to_collection` must skip `AtomArrayPlus`.** The lightning
utility walks a `Sequence` and rebuilds it element by element.
`AtomArrayPlus` is one, but it is not a sequence of atoms - it is a single
structure. The utility splits it into a per-atom list and then rebuilds it,
and the constructor receives a list where it expects a length, so numpy
reports `dimension 3997`. The shim returns the object untouched:

```python
import lightning_utilities.core.apply_func as lu_apply
from atomworks.io.utils.atom_array_plus import AtomArrayPlus

_orig_slow = lu_apply._apply_to_collection_slow

def _patched_slow(data, *args, **kwargs):
    if isinstance(data, AtomArrayPlus):
        return data
    return _orig_slow(data, *args, **kwargs)

lu_apply._apply_to_collection_slow = _patched_slow
```

---

## 5. Engines that cannot be installed here at all

Each of these fails for the same underlying reason - the CUDA 13 runtime
wheels or the torch release they need are `manylinux_2_28`:

| Engine | Reason |
|---|---|
| BoltzGen | requires torch 2.13.0+cu130 (`manylinux_2_28`) |
| RFdiffusion3 | requires torch 2.13.0 (`manylinux_2_28`) |
| Chai-1 | CUDA 13 stack (`nvidia-cublas` 13.x) |
| Protenix | CUDA 13 stack (`nvidia-cublas` 13.x) |
| RoseTTAFold3 | CUDA 13 stack (`nvidia-cublas` 13.x) |
| AlphaFold3 (jax) | CUDA 13 stack (`nvidia-cublas` 13.x) |

Two more fail for a different reason, and it is worth separating them out,
because the fix is not a version pin:

| Engine | Reason |
|---|---|
| AtlasFold | the stack installs, but the weights live on huggingface.co |
| OpenFold3 | same |

A third group is *installable* but blocked by the network (see below):
anything whose weights only exist on huggingface.co.

---

## 6. When the network is restricted

On the reference cluster the reachable set was narrow:

| Host | Reachable | Consequence |
|---|---|---|
| pypi.org | yes | packages install normally |
| conda-forge | yes | conda/mamba installs normally |
| download.pytorch.org | yes | torch wheels |
| data.dgl.ai | yes | the DGL wheel RFdiffusion needs |
| github.com / codeload | **no** | upstream source cannot be cloned |
| huggingface.co | **no** | model weights cannot be fetched |
| bioconda | **no** | mmseqs2 and other bioconda-only tools |

### When github.com is blocked

Blocked GitHub is usually *not* the blocker, because the engine bundles
often ship the upstream source as a tarball. Use it:

```bash
tar xzf stock/<project>-<commit>.tar.gz
```

If no tarball is vendored, fetch the release archive through a mirror that
is reachable from the host, or transfer it in from a machine with access.
The rule is the same as for any other artifact: the code has to arrive
somehow, and the blocked host only means it cannot arrive by itself.

### When huggingface.co is blocked

Model weights are the real casualty. There are three workable options, in
order of preference:

1. **Pre-seed the cache on a machine that can reach the hub**, then copy the
   cache directory over. Point `HF_HOME` (or the engine's own cache
   variable) at the copy. Note that the weights are several GB, so this is
   a transfer, not a download.
2. **Fetch the files with a ranged, parallel downloader** from a host with
   access, if the files are large enough that a single stream is throttled.
3. **Use a different, already-present model** for that role in the pipeline.
   This is a real option for the scoring side: a second, independent model is
   what you want there anyway, so substituting an equivalent one degrades
   the ranking slightly but not the method.

For ESMFold2 specifically, loading in offline mode from a pre-seeded cache
is the supported path. The failure mode when the cache is incomplete is
unpleasant: the code attempts a download and hangs until the request times
out, rather than reporting a missing file.

### When bioconda is blocked

Some tools are published *only* on bioconda. mmseqs2 is the common one.
Options, in order:

1. **Reuse a binary that already exists** on the host or on a shared
   filesystem. This is the cheapest fix and the one that works when the
   tool was installed before the block.
2. **Build it from source** with the tool's own build system. mmseqs2 builds
   from a single checkout with CMake and has no unusual dependencies.
3. **Find a conda-forge equivalent.** Many bioconda-only packages have a
   conda-forge counterpart now, though not all, and the versions are not
   always the same.

### When pypi.org is blocked

Point pip at a mirror (`PIP_INDEX_URL`) or pre-download the wheels onto
the host and install with `--no-index --find-links`. The second option is
the one that survives a mirror also being blocked.

Whatever route you take, set `PIP_INDEX_URL` and the conda mirror
configuration *in the environment*, not in your shell history. The person who
inherits this cluster will not read your shell history.

---

## 7. The doctor

```python
from orthobinder.compat import doctor, print_report

print_report(doctor())
```

The doctor checks the glibc version against the `manylinux_2_28` boundary,
the Python version, GPU visibility via `nvidia-smi`, reachability of the
five hosts above, and — for each engine you point it at — whether the
interpreter and the weights are actually on disk. Every finding carries an
action, because a report that says "glibc is old" without saying what to do
about it is a report nobody acts on.

All external lookups go through an injectable `Probes` bundle, so the
report is a pure function of what it observed:

```python
from orthobinder.compat import Probes, doctor

probes = Probes(
    glibc_version=lambda: "2.17",
    python_version=lambda: "3.10.21",
    nvidia_smi=lambda: None,
    http_ok=lambda url: False,
)
report = doctor(probes=probes)
```

This is how the test suite describes a CentOS 7 host with a blocked network
on a laptop in a different decade, and it is why the tests need no GPU and
no network.

The command line entry point is `main()`, which prints the report and exits
non-zero when something is wrong:

```bash
python -c "from orthobinder.compat.doctor import main; main()"
```

It takes `--no-network` and `--no-gpu` for hosts where those probes are
not wanted or not possible. The package's own `orthobinder doctor` command
calls `doctor()` and `render_report()` directly.

---

## 8. A worked example of the reference layout

The layout below is an **example** of how one cluster was arranged. It is
illustrative, not a specification, and nothing in `orthobinder` depends on
it — every path here is supplied by the caller.

```
<home>/                     shared filesystem
├── proteindesign/          project root
│   ├── env/                environment definitions and rebuild scripts
│   │   ├── environment.yml
│   │   ├── setup_env.sh
│   │   └── install_bindcraft2.sh
│   ├── config/paths.sh     environment variables (PD_ROOT, PD_WEIGHTS, ...)
│   ├── code/tools/         wrappers, including the RFD4 patch shim
│   ├── data/               shared static data
│   └── runs/<target>/      one directory per target
├── miniconda3/envs/        conda environments (one per engine family)
└── .cache/                 model caches (colabfold, huggingface)
```

Two habits from that layout are worth copying regardless of where things
live:

- **One environment per engine family, never one shared environment.** The
  numpy 1.x / 2.x conflict between Boltz-2 and newer tooling is real, and
  sharing an interpreter means one of the two is always broken.
- **The compatibility patches live in a wrapper next to the engine, not in
  the engine's own source.** When the engine is upgraded, the wrapper is
  the only thing that has to be re-checked.

---

## 9. Checklist for a new host

1. `ldd --version` — if glibc < 2.28, every `manylinux_2_28` wheel is out.
2. `gcc --version` — below GCC 5, source builds of anything modern are out.
3. `nvidia-smi` — no device, no design run.
4. `python -V` — 3.10 or newer for orthobinder itself; check each engine
   separately, they disagree.
5. Check the five hosts from section 6 and note which are blocked.
6. Build the environments with the pins from section 3, family by family.
7. Run the doctor and work through its "what to do" list.

The last step is the one people skip, and it is the one that catches the
missing weight and the wrong Python minor version before the expensive job
starts.
