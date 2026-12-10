"""Machine-readable pin matrix for the design engines orthobinder drives.

Every entry answers the same four questions for one engine:

* which Python version works,
* which package versions must be pinned,
* which upstream requirement had to be relaxed, and why,
* which model weights the engine needs at runtime.

The pins are not opinions. Each one records a constraint that was measured on
a CentOS 7 host (glibc 2.17, GCC 4.8.5) - the oldest Linux that many
bioinformatics clusters still run, and the one where the current "just pip
install it" advice breaks. Where an upstream requirement could be met as
published, 'relaxed_requirement' is None and the pin still records *why* that
version is the correct one.

This module is data, not prose, so it can be rendered, diffed and tested. The
narrative form of the same material lives in docs/compat-centos7.md.

Nothing here is host specific: no absolute paths, no target structures, no
sequences. Weights are described by name and origin only; the caller supplies
the location.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

__all__ = [
    "ALIASES",
    "CUDNN_PIN",
    "EnginePin",
    "EngineStatus",
    "GLIBC_CENTOS7",
    "GLIBC_MANYLINUX_2_28",
    "JAX_PIN",
    "NUMPY_1X_PIN",
    "PackagePin",
    "PIN_MATRIX",
    "WeightSpec",
    "as_dict",
    "engine_names",
    "get_engine_pin",
    "pin_matrix",
]


# --- host constants -------------------------------------------------------
#
# These are the numbers the whole matrix is built around. glibc 2.17 is what
# CentOS 7 ships; any wheel tagged manylinux_2_28 demands glibc >= 2.28 and
# therefore cannot be loaded there, no matter how pip is configured.

GLIBC_CENTOS7 = "2.17"
GLIBC_MANYLINUX_2_28 = "2.28"

#: Newest jax that loads on glibc 2.17 (its XLA is built against cuDNN 9.5).
JAX_PIN = "0.5.3"
#: Newest cuDNN with a glibc-2.17-installable wheel; 9.8+ is manylinux_2_28.
CUDNN_PIN = "9.5.0.50"
#: numpy 1.x is required by Boltz-2 and is the stable pairing for numba/OpenMM.
NUMPY_1X_PIN = "1.26.4"


class EngineStatus(str, Enum):
    """How an engine behaves on a glibc-2.17 / CUDA-12 host.

    WORKS runs with the published requirements. DEGRADED runs only after a
    documented relaxation (older pins, patched API calls). NOT_INSTALLABLE
    cannot be installed there at all, and the entry says why in one line.
    """

    WORKS = "works"
    DEGRADED = "degraded"
    NOT_INSTALLABLE = "not_installable"


@dataclass(frozen=True)
class PackagePin:
    """One pinned package.

    Attributes:
        name: distribution name as it must be given to pip/conda.
        version: the version or version range to install.
        reason: why this version and not the newest one. Never empty.
        min_glibc: lowest glibc the published wheel needs, when known.
            None means "not determined", not "no requirement".
        install: how the package is obtained.
    """

    name: str
    version: str
    reason: str
    min_glibc: float | None = None
    install: str = "pip"


@dataclass(frozen=True)
class WeightSpec:
    """A model weight file or directory an engine needs at runtime.

    Attributes:
        name: stable identifier, used as the key in
            orthobinder.compat.doctor.EnginePaths.
        description: what the weight is, in human terms.
        origin: where the weight comes from (upstream project, CDN, ...).
        required: whether a missing weight makes the engine unusable.
        note: extra caveat worth knowing before debugging a missing file.
    """

    name: str
    description: str
    origin: str
    required: bool = True
    note: str = ""


@dataclass(frozen=True)
class EnginePin:
    """Everything known about running one engine on an old-glibc host.

    Attributes:
        engine: display name.
        key: lookup key, for example "bindcraft2".
        status: see EngineStatus.
        python: Python version that works, or None when the engine cannot be
            installed here and therefore has no working version.
        reason: why this entry looks the way it does. Never empty.
        relaxed_requirement: the upstream requirement that had to be given up,
            phrased as "upstream wanted X, we install Y". None when the
            published requirements could be met as-is.
        packages: the pins that matter, with the reason for each.
        weights: the weights the engine needs.
        notes: runtime facts that are not pins but bite during installation
            or the first run.
    """

    engine: str
    key: str
    status: EngineStatus
    python: str | None
    reason: str
    relaxed_requirement: str | None = None
    packages: tuple[PackagePin, ...] = ()
    weights: tuple[WeightSpec, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def installable(self) -> bool:
        """True when the engine can be installed on this class of host."""
        return self.status is not EngineStatus.NOT_INSTALLABLE

    def package(self, name: str) -> PackagePin | None:
        """Look up one pinned package by distribution name."""
        for pin in self.packages:
            if pin.name == name:
                return pin
        return None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view of this entry."""
        return {
            "engine": self.engine,
            "key": self.key,
            "status": self.status.value,
            "python": self.python,
            "reason": self.reason,
            "relaxed_requirement": self.relaxed_requirement,
            "packages": [
                {
                    "name": p.name,
                    "version": p.version,
                    "reason": p.reason,
                    "min_glibc": p.min_glibc,
                    "install": p.install,
                }
                for p in self.packages
            ],
            "weights": [
                {
                    "name": w.name,
                    "description": w.description,
                    "origin": w.origin,
                    "required": w.required,
                    "note": w.note,
                }
                for w in self.weights
            ],
            "notes": list(self.notes),
        }


# --- the matrix ------------------------------------------------------------

_BINDCRAFT_V1 = EnginePin(
    engine="BindCraft v1",
    key="bindcraft-v1",
    status=EngineStatus.WORKS,
    python="3.10",
    reason=(
        "Runs as published on a CUDA-12 / glibc-2.17 host. The only real "
        "constraint is the jax/cuDNN pairing: jax 0.6 and newer are compiled "
        "against cuDNN 9.8, and every cuDNN 9.8+ wheel is manylinux_2_28, so "
        "on glibc 2.17 the newest usable pair is jax 0.5.3 with cuDNN 9.5."
    ),
    packages=(
        PackagePin(
            "jax",
            JAX_PIN,
            "jax 0.6+ links against cuDNN 9.8, whose wheels are manylinux_2_28 "
            "and cannot be loaded on glibc 2.17; 0.5.3 is the newest release "
            "whose XLA matches cuDNN 9.5.",
            min_glibc=2.17,
        ),
        PackagePin(
            "jaxlib",
            JAX_PIN,
            "Must match the jax release exactly; 0.5.3 ships manylinux2014 "
            "wheels, which are the newest jaxlib that installs here.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            NUMPY_1X_PIN,
            "numpy 2.x drops the manylinux2014 wheels this environment is built "
            "on and breaks the numba/OpenMM stack that shares the interpreter.",
            min_glibc=2.17,
        ),
        PackagePin(
            "dm-haiku",
            "0.0.17",
            "Required by the ColabDesign/AlphaFold2 JAX code path that does the "
            "structure prediction inside the design loop.",
            min_glibc=2.17,
        ),
        PackagePin(
            "pyrosetta",
            "conda-forge, unpinned",
            "Interface scoring needs PyRosetta, which is conda-only and also "
            "needs a system libgfortran.so.5 present on the host.",
            install="conda",
        ),
    ),
    weights=(
        WeightSpec(
            name="alphafold2_params",
            description="AlphaFold2 parameter files (model 1-5 plus the multimer v3 set)",
            origin="BindCraft parameter directory",
        ),
        WeightSpec(
            name="proteinmpnn_weights",
            description="ProteinMPNN sequence-design weights (soluble set)",
            origin="ColabDesign mpnn weights",
        ),
    ),
    notes=(
        "ffmpeg and libgfortran.so.5 must both exist on the host. Without "
        "ffmpeg a finished trajectory is silently discarded at packaging "
        "time; without libgfortran.so.5 the PyRosetta interface score crashes "
        "the process. Both failures happen after the expensive design step, "
        "so from the outside they look like 'ran for hours, produced nothing'.",
    ),
)

_BINDCRAFT2 = EnginePin(
    engine="BindCraft2",
    key="bindcraft2",
    status=EngineStatus.DEGRADED,
    python="3.12",
    reason=(
        "Upstream asks for jax >= 0.11, whose jaxlib requires __glibc >= 2.28. "
        "On glibc 2.17 that wheel cannot be installed, and pip's fallback to a "
        "source build then dies on GCC 4.8.5, which does not support C++17. "
        "The fix is a downgrade of the whole jax family to 0.5.3 (manylinux2014) "
        "with cuDNN 9.5.0.50, which is the newest cuDNN that installs here."
    ),
    relaxed_requirement=(
        "upstream: jax >= 0.11, < 0.12 -> install jax/jaxlib/jax-cuda12-plugin/"
        "jax-cuda12-pjrt 0.5.3 with nvidia-cudnn-cu12 9.5.0.50"
    ),
    packages=(
        PackagePin(
            "jax",
            JAX_PIN,
            "The 0.11 line is manylinux_2_28 only; 0.5.3 is the newest release "
            "that installs and runs on glibc 2.17, and the only one whose XLA "
            "matches cuDNN 9.5.",
            min_glibc=2.17,
        ),
        PackagePin(
            "jaxlib",
            JAX_PIN,
            "jaxlib 0.11.0 would require __glibc >= 2.28; the 0.5.3 wheels are "
            "manylinux2014.",
            min_glibc=2.17,
        ),
        PackagePin(
            "jax-cuda12-plugin",
            JAX_PIN,
            "Must be the same version as jaxlib or the CUDA plugin will not load.",
            min_glibc=2.17,
        ),
        PackagePin(
            "jax-cuda12-pjrt",
            JAX_PIN,
            "Same version as jaxlib; a mismatch shows up as 'no CUDA devices' "
            "rather than an install error.",
            min_glibc=2.17,
        ),
        PackagePin(
            "nvidia-cudnn-cu12",
            CUDNN_PIN,
            "The last cuDNN release with an installable wheel here. 9.8+ is "
            "manylinux_2_28, and jaxlib 0.6/0.7 XLA is compiled against 9.8, so "
            "a newer cuDNN with an older jaxlib reports a version mismatch at "
            "startup.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            NUMPY_1X_PIN,
            "Pinned to the same 1.x as the working BindCraft environment; the "
            "2.x line has no manylinux2014 wheels for this combination.",
            min_glibc=2.17,
        ),
        PackagePin(
            "scipy",
            "1.15.2",
            "Matched to numpy 1.26.4 and to the jax 0.5.3 stack.",
            min_glibc=2.17,
        ),
        PackagePin(
            "ml_dtypes",
            "0.5.1",
            "0.5.3 and newer publish only manylinux_2_27/2_28 wheels.",
            min_glibc=2.17,
        ),
        PackagePin(
            "biotite",
            "1.4.0",
            "Last 1.x release; the 2.x line moved structure APIs that the "
            "engine still calls the 1.x way.",
            min_glibc=2.17,
        ),
        PackagePin(
            "contourpy",
            "1.3.2",
            "Newer contourpy requires numpy >= 2.3, which has no binary wheel "
            "here and would be compiled from source.",
            min_glibc=2.17,
        ),
        PackagePin(
            "matplotlib",
            "3.9.4",
            "Pinned to the version whose contourpy dependency stays on 1.x.",
            min_glibc=2.17,
        ),
        PackagePin(
            "dm-haiku",
            "0.0.16",
            "The version the jax 0.5.3 stack is tested against.",
            min_glibc=2.17,
        ),
        PackagePin(
            "optax",
            "0.2.8",
            "Optimizer library required by the training code path.",
            min_glibc=2.17,
        ),
        PackagePin(
            "chex",
            "0.1.90",
            "Test and utility helpers used by the engine's own scripts.",
            min_glibc=2.17,
        ),
        PackagePin(
            "biopython",
            "unpinned",
            "The distribution is named 'biopython'. 'pip install Bio' installs "
            "an unrelated legacy package whose dependencies drag pandas into a "
            "source build, which then fails on GCC 4.8.5 with "
            "'C++ Compiler does not support -std=c++17'.",
        ),
    ),
    weights=(
        WeightSpec(
            name="alphafold2_params",
            description="AlphaFold2 parameter files (about 5.3 GB)",
            origin="engine weight fetch command or the BindCraft parameter directory",
        ),
        WeightSpec(
            name="proteinmpnn_weights",
            description="ProteinMPNN sequence-design weights",
            origin="shipped with the engine package",
            required=False,
            note="The engine installs these with the package itself.",
        ),
    ),
    notes=(
        "Install the engine itself with --no-deps. Otherwise pip resolves the "
        "declared jax >= 0.11 requirement and drags jaxlib back to a "
        "manylinux_2_28 wheel, which cannot be installed here.",
        "The optional cuequivariance acceleration publishes per-CUDA-major "
        "wheels; if it does not install, the engine falls back to a slower "
        "path and stays functional.",
        "The XLA CPU thread pool sizes itself from the visible core count. On "
        "a 128-core node one process can spawn about 392 threads and hit the "
        "cgroup pids limit, failing with pthread_create EAGAIN. Limit the "
        "process with taskset to roughly 16 cores to bring the thread count down.",
    ),
)

_RFDIFFUSION1 = EnginePin(
    engine="RFdiffusion1",
    key="rfdiffusion1",
    status=EngineStatus.WORKS,
    python="3.11",
    reason=(
        "The CUDA-12.1 stack of this engine is old enough to have "
        "manylinux1 or manylinux_2_17 wheels, so it installs as published on "
        "glibc 2.17. The installation procedure is the unusual part: "
        "dependencies are installed with --no-deps from a lock file, which "
        "leaves the nvidia-* runtime packages out and requires adding them by "
        "hand."
    ),
    packages=(
        PackagePin(
            "torch",
            "2.4.0+cu121",
            "2.4.0 is the newest release whose PyPI wheel is manylinux1, i.e. "
            "loadable on glibc 2.17; the CUDA 12.1 build matches the driver.",
            min_glibc=2.17,
        ),
        PackagePin(
            "dgl",
            "2.4.0+cu124",
            "The DGL wheel for this torch/CUDA pair comes from its own index. "
            "Installed with --no-deps, the nvidia-* runtime packages are not "
            "pulled in and must be added explicitly.",
            min_glibc=2.17,
        ),
        PackagePin(
            "triton",
            "3.0.0",
            "Bundled with torch 2.4.0; a newer triton expects a newer torch.",
            min_glibc=2.17,
        ),
        PackagePin(
            "nvidia-cudnn-cu12",
            "9.1.0.70",
            "Must be added explicitly after a --no-deps install, otherwise the "
            "failure surfaces as ImportError: libcudnn.so.9.",
            min_glibc=2.17,
        ),
        PackagePin(
            "nvidia-cublas-cu12",
            "12.1.3.1",
            "Same reason: the --no-deps install omits the CUDA runtime.",
            min_glibc=2.17,
        ),
    ),
    weights=(
        WeightSpec(
            name="rfdiffusion_base_ckpt",
            description="Base diffusion checkpoint (about 484 MB)",
            origin="RFdiffusion model zoo",
            note="Both checkpoints are required; load_checkpoint raises "
            "FileNotFoundError when only one of them is present.",
        ),
        WeightSpec(
            name="rfdiffusion_complex_ckpt",
            description="Complex-design checkpoint (about 484 MB)",
            origin="RFdiffusion model zoo",
            note="Both checkpoints are required; load_checkpoint raises "
            "FileNotFoundError when only one of them is present.",
        ),
    ),
    notes=(
        "Installing with --no-deps omits the nvidia-* packages; add them "
        "explicitly or the import fails with libcudnn.so.9.",
        "The model zoo host throttles per connection (roughly 30 KB/s on a "
        "single stream). Parallel range requests reach a usable rate; see the "
        "weights-fetching helper in the reference workspace.",
    ),
)

_RFD4_PROTEINA = EnginePin(
    engine="RFD4-Proteina",
    key="rfd4-proteina",
    status=EngineStatus.DEGRADED,
    python="3.12",
    reason=(
        "Upstream requires torch >= 2.11, and torch 2.11 publishes only "
        "manylinux_2_28 wheels, so it cannot be installed on glibc 2.17. "
        "Downgrading to torch 2.6.0 works, at the price of four API "
        "differences that have to be patched at startup; the patches are "
        "listed in docs/compat-centos7.md and in the engine wrapper."
    ),
    relaxed_requirement="upstream: torch >= 2.11 -> install torch 2.6.0+cu124",
    packages=(
        PackagePin(
            "torch",
            "2.6.0+cu124",
            "2.11 and newer are manylinux_2_28 only. 2.6.0 is the newest "
            "release that installs here and provides the CUDA 12.4 build the "
            "driver wants.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            "2.2.6",
            "The last numpy with manylinux2014 wheels; numpy 2.5 has only a "
            "source distribution that needs numpy >= 2.1 and would be compiled "
            "locally.",
            min_glibc=2.17,
        ),
        PackagePin(
            "biotite",
            "2.0.0",
            "Required exactly by atomworks. The 2.x structure API differs from "
            "1.x in exactly the ways the engine wrapper patches.",
            min_glibc=2.17,
        ),
        PackagePin(
            "pyarrow",
            "17.0.0",
            "Newer pyarrow has no glibc-2.17-installable wheel.",
            min_glibc=2.17,
        ),
    ),
    weights=(
        WeightSpec(
            name="rfd4_proteina_weights",
            description="RFD4-Proteina model weights",
            origin="Hugging Face (nvidia/RFD4-Proteina)",
            note="The hub host is unreachable from some clusters; pre-seed the "
            "local cache when that is the case.",
        ),
    ),
    notes=(
        "Four compatibility patches are required: "
        "torch.fx.experimental.symbolic_shapes.has_static_value, "
        "torch.optim.Muon, atomworks.io.utils.io_utils.to_cif_string, and the "
        "biotite 2.0 changes to connect_via_residue_names and superimpose.",
        "Two extra runtime shims: torch.compile must run with fullgraph=False "
        "because torch 2.6 cannot trace the newer annotations, and the "
        "lightning apply_to_collection path must skip AtomArrayPlus, which "
        "otherwise gets split into a per-atom list and fails on numpy shape "
        "checks.",
    ),
)

_PROTEINMPNN = EnginePin(
    engine="ProteinMPNN",
    key="proteinmpnn",
    status=EngineStatus.WORKS,
    python="3.10",
    reason=(
        "A small, self-contained torch program. It shares the BindCraft "
        "environment, so the only pins are the CUDA-12 torch build and a numpy "
        "1.x that keeps numba and OpenMM stable in the same interpreter."
    ),
    packages=(
        PackagePin(
            "torch",
            "2.5.1+cu124",
            "CUDA 12.4 build; the wheel from the PyTorch index installs and "
            "runs on glibc 2.17.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            NUMPY_1X_PIN,
            "numpy 1.x is the stable pairing for the numba and OpenMM stack "
            "that shares this interpreter.",
            min_glibc=2.17,
        ),
        PackagePin(
            "biopython",
            "1.84",
            "Sequence handling; the distribution name is 'biopython', not 'Bio'.",
        ),
    ),
    weights=(
        WeightSpec(
            name="proteinmpnn_weights",
            description="ProteinMPNN weights, soluble model set (v_48_020.pkl)",
            origin="ColabDesign mpnn weights",
        ),
    ),
    notes=(
        "This engine produces sequences only, not backbones. A pipeline that "
        "feeds it backbone-generator output must keep the two chain orders "
        "consistent: some generators renumber the target from 1..N, others "
        "keep the original numbering.",
    ),
)

_BOLTZ2 = EnginePin(
    engine="Boltz-2",
    key="boltz2",
    status=EngineStatus.DEGRADED,
    python="3.10",
    reason=(
        "Boltz-2 itself requires numpy >= 1.26, < 2.0, so numpy must stay on "
        "the 1.x line. The CUDA-13 build that ships in engine bundles cannot "
        "be installed here (its nvidia-cublas 13.x wheels need glibc >= 2.28), "
        "so the pipeline runs against a CUDA-12.4 torch build instead. "
        "Boltz-2 is used for cross-scoring, never as the generator, so a "
        "different model family from the design engines is exactly what is "
        "wanted."
    ),
    relaxed_requirement=(
        "CUDA-13 build (torch 2.13+cu130) -> torch 2.5.1+cu124, because the "
        "CUDA 13 runtime wheels are manylinux_2_28"
    ),
    packages=(
        PackagePin(
            "torch",
            "2.5.1+cu124",
            "The CUDA 13 bundle needs glibc >= 2.28; the 12.4 build runs here.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            NUMPY_1X_PIN,
            "Hard requirement of Boltz-2: numpy >= 1.26, < 2.0. numpy 2.x is "
            "rejected by the resolver and also destabilises OpenMM and numba "
            "in the same environment.",
            min_glibc=2.17,
        ),
        PackagePin(
            "biopython",
            "1.84",
            "Sequence and structure handling.",
        ),
    ),
    weights=(
        WeightSpec(
            name="boltz2_checkpoint",
            description="Boltz-2 checkpoint (affinity and confidence modules, about 5.8 GB)",
            origin="Boltz-2 checkout checkpoint directory",
        ),
    ),
    notes=(
        "Keep this interpreter separate from any environment that needs numpy "
        "2.x; the constraint runs in both directions.",
        "Use it for scoring only. Predicting with the same model that "
        "generated a design hides generator bias, which is the failure mode "
        "orthobinder exists to surface.",
    ),
)

_ESMFOLD2 = EnginePin(
    engine="ESMFold2",
    key="esmfold2",
    status=EngineStatus.DEGRADED,
    python="3.10",
    reason=(
        "Upstream pins torch 2.13+cu130 and Python 3.12; the CUDA 13 runtime "
        "wheels need glibc >= 2.28, so neither is installable on glibc 2.17. "
        "The model runs with torch 2.5.1+cu124 on Python 3.10 through the "
        "upstream-supported pure PyTorch path, without flash-attn or "
        "transformer_engine."
    ),
    relaxed_requirement=(
        "upstream: torch 2.13+cu130 on Python 3.12 -> torch 2.5.1+cu124 on "
        "Python 3.10, using the pure PyTorch fallback"
    ),
    packages=(
        PackagePin(
            "torch",
            "2.5.1+cu124",
            "The CUDA-12.4 build loads on glibc 2.17; the pinned CUDA-13 build "
            "does not.",
            min_glibc=2.17,
        ),
        PackagePin(
            "transformers",
            "4.57.6",
            "The release that works with the torch 2.5 line; newer releases "
            "expect newer torch.",
            min_glibc=2.17,
        ),
        PackagePin(
            "esm",
            "3.3.0",
            "Protein language model used by the folding stack.",
            min_glibc=2.17,
        ),
        PackagePin(
            "numpy",
            NUMPY_1X_PIN,
            "numpy 1.x keeps the rest of the scientific stack stable.",
            min_glibc=2.17,
        ),
    ),
    weights=(
        WeightSpec(
            name="esmfold2_weights",
            description="ESMFold2 weights",
            origin="Hugging Face hub cache, pre-seeded offline",
            note="The hub host is unreachable from some clusters, so the cache "
            "must be filled by a machine that can reach it.",
        ),
    ),
    notes=(
        "flash-attn and transformer_engine are deliberately not installed. The "
        "upstream pure PyTorch fallback is supported and is what runs here.",
        "The weights are loaded from a local cache in offline mode; a missing "
        "cache entry shows up as a download attempt that hangs until it times "
        "out, not as a clear file-not-found error.",
    ),
)

_NOT_INSTALLABLE = (
    EnginePin(
        engine="BoltzGen",
        key="boltzgen",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="Requires torch 2.13.0+cu130, whose wheels are manylinux_2_28.",
    ),
    EnginePin(
        engine="RFdiffusion3",
        key="rfdiffusion3",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="Requires torch 2.13.0, whose wheels are manylinux_2_28.",
    ),
    EnginePin(
        engine="Chai-1",
        key="chai1",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="CUDA 13 runtime stack; nvidia-cublas 13.x wheels need glibc >= 2.28.",
    ),
    EnginePin(
        engine="Protenix",
        key="protenix",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="CUDA 13 runtime stack; nvidia-cublas 13.x wheels need glibc >= 2.28.",
    ),
    EnginePin(
        engine="RoseTTAFold3",
        key="rosettafold3",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="CUDA 13 runtime stack; nvidia-cublas 13.x wheels need glibc >= 2.28.",
    ),
    EnginePin(
        engine="AlphaFold3 (jax)",
        key="af3-jax",
        status=EngineStatus.NOT_INSTALLABLE,
        python=None,
        reason="CUDA 13 runtime stack; nvidia-cublas 13.x wheels need glibc >= 2.28.",
    ),
)


_PIN_MATRIX: dict[str, EnginePin] = {
    entry.key: entry
    for entry in (
        _BINDCRAFT_V1,
        _BINDCRAFT2,
        _RFDIFFUSION1,
        _RFD4_PROTEINA,
        _PROTEINMPNN,
        _BOLTZ2,
        _ESMFOLD2,
        *_NOT_INSTALLABLE,
    )
}

#: The pin matrix, keyed by engine key. Read-only.
PIN_MATRIX: Mapping[str, EnginePin] = MappingProxyType(_PIN_MATRIX)


#: Alternative spellings that resolve to a key in the matrix. People
#: type these names; the matrix keys are the canonical ones.
ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "bindcraft": "bindcraft-v1",
        "bindcraft1": "bindcraft-v1",
        "bc1": "bindcraft-v1",
        "bc2": "bindcraft2",
        "rfdiffusion": "rfdiffusion1",
        "rfd1": "rfdiffusion1",
        "rfd4": "rfd4-proteina",
        "mpnn": "proteinmpnn",
        "boltz": "boltz2",
        "esmfold": "esmfold2",
        # Spellings that differ from the canonical key only in punctuation.
        "protenix_v1": "protenix",
        "protenix_v2": "protenix",
        "af3_jax": "af3-jax",
        # The CUDA-13 build of Boltz-2 is the variant that cannot be
        # installed; the entry describes the working CUDA-12 build.
        "boltz2-upstream": "boltz2",
    }
)


def pin_matrix() -> Mapping[str, EnginePin]:
    """Return the pin matrix (a read-only mapping of key to EnginePin)."""
    return PIN_MATRIX


def engine_names() -> tuple[str, ...]:
    """Keys of every engine in the matrix, installable ones first."""
    installable = [k for k, v in _PIN_MATRIX.items() if v.installable]
    blocked = [k for k, v in _PIN_MATRIX.items() if not v.installable]
    return tuple(installable + blocked)


def get_engine_pin(engine: str) -> EnginePin:
    """Look up one engine by key or display name.

    Raises:
        KeyError: if the engine is unknown. The message lists the known keys.
    """
    if engine in _PIN_MATRIX:
        return _PIN_MATRIX[engine]
    lowered = engine.strip().lower()
    alias = ALIASES.get(lowered)
    if alias is not None and alias in _PIN_MATRIX:
        return _PIN_MATRIX[alias]
    for entry in _PIN_MATRIX.values():
        if entry.key == lowered or entry.engine.lower() == lowered:
            return entry
    raise KeyError(f"unknown engine {engine!r}; known: {', '.join(engine_names())}")


def as_dict() -> dict[str, Any]:
    """The whole matrix as JSON-serialisable data."""
    return {key: entry.to_dict() for key, entry in _PIN_MATRIX.items()}
