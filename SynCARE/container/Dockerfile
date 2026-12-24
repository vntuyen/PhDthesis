# syntax=docker/dockerfile:1
# check=skip=FromPlatformFlagConstDisallowed
# =============================================================================
# container/Dockerfile  —  every Python environment of SynCARE in one image
#
#   /opt/syncare_env    main environment: torch 2.8.0 built for CUDA 12.6 (kernels for V100 to
#                       H100), tabpfn 10.2.0, requirements.txt  (Stage 1 and 2, TabSurv, the 14
#                       methods, the evaluation and the report)
#   /opt/gen_env        the 8 baseline generators: synthcity, SDV (requirements-generators.txt),
#                       torch 2.2.2 CPU build (synthcity needs torch < 2.3; the generators run in
#                       the CPU job), torchvision etc. from the same CPU index
#   /opt/CTAB-GAN-Plus  the official CTAB-GAN+ code
#
# Code, data, checkpoint and results stay outside the image and are bound at run time, so
# the image does not change when the code does.  On a cluster the image runs as one
# Singularity / Apptainer file (.sif): no Python files on the cluster's file system.
# Build, from the repository's folder:  docker build -f container/Dockerfile -t syncare .
# and as one .sif (Docker on macOS or Linux):  bash container/build_on_mac.sh
# Under Singularity the image is read-only and runs as the user: caches go to CACHE_ROOT
# (run_experiment.sh), never into /opt.
# =============================================================================
# linux/amd64 on purpose: x86-64 cluster nodes, whatever machine builds it (hence the check=skip line at the top)
FROM --platform=linux/amd64 python:3.10-slim-bookworm

ARG TORCH_VERSION=2.8.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG TABPFN_SPEC=tabpfn==10.2.0
ARG GEN_TORCH_VERSION=2.2.2
ARG GEN_TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG REQUIRE_SM=sm_70

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

# git (CTAB-GAN+), compilers (packages built from source; pykeops compiles at run time)
RUN apt-get update \
 && apt-get install -y --no-install-recommends git build-essential cmake procps \
 && rm -rf /var/lib/apt/lists/*

# constraints-*.txt: version pins (empty = the newest compatible versions); container/pin_versions.sh writes
# them from the image that produced the published results
COPY requirements.txt requirements-generators.txt container/constraints-main.txt container/constraints-gen.txt \
     /opt/syncare-requirements/

# ---- main environment ------------------------------------------------------------------
RUN python -m venv /opt/syncare_env \
 && /opt/syncare_env/bin/pip install --upgrade pip \
 && tag="${TORCH_INDEX_URL%/}" && tag="${tag##*/}" \
 && /opt/syncare_env/bin/pip install "torch==${TORCH_VERSION}+${tag}" --index-url "${TORCH_INDEX_URL}" \
 && /opt/syncare_env/bin/python -c "import torch; print('torch==' + torch.__version__)" > /opt/syncare_env/syncare-constraints.txt \
 && /opt/syncare_env/bin/pip install -r /opt/syncare-requirements/requirements.txt "${TABPFN_SPEC}" \
        -c /opt/syncare_env/syncare-constraints.txt -c /opt/syncare-requirements/constraints-main.txt \
 && (/opt/syncare_env/bin/pip check || true) \
 && /opt/syncare_env/bin/pip freeze > /opt/syncare_env/syncare-freeze.txt

# torch has torch.nn.attention (tabpfn) and V100 kernels; every module imports
RUN REQUIRE_SM="${REQUIRE_SM}" /opt/syncare_env/bin/python - <<'PY'
import importlib, os, sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: F401
flags = torch._C._cuda_getArchFlags() or ""
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}; GPU kernels: {flags})")
need = os.environ.get("REQUIRE_SM", "")
if need and need not in flags.split():
    sys.exit(f"this torch build has no {need} kernels")
for m in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow", "lifelines", "sksurv",
          "xgboost", "econml", "tabpfn"]:
    importlib.import_module(m)
import tabpfn
print("tabpfn", tabpfn.__version__, "- all modules import")
PY

# ---- generator environment -------------------------------------------------------------
RUN python -m venv /opt/gen_env \
 && /opt/gen_env/bin/pip install --upgrade pip \
 && tag="${GEN_TORCH_INDEX_URL%/}" && tag="${tag##*/}" \
 && /opt/gen_env/bin/pip install "torch==${GEN_TORCH_VERSION}+${tag}" --index-url "${GEN_TORCH_INDEX_URL}" \
 && /opt/gen_env/bin/python -c "import torch; print('torch==' + torch.__version__)" > /opt/gen_env/syncare-constraints.txt \
 && /opt/gen_env/bin/pip install -r /opt/syncare-requirements/requirements-generators.txt \
        -c /opt/gen_env/syncare-constraints.txt -c /opt/syncare-requirements/constraints-gen.txt \
        --extra-index-url "${GEN_TORCH_INDEX_URL}" \
 && /opt/gen_env/bin/pip freeze > /opt/gen_env/syncare-freeze.txt \
 && git clone --depth 1 https://github.com/Team-TUD/CTAB-GAN-Plus /opt/CTAB-GAN-Plus

# the checks of the repository itself, on the code of this build (not kept in the image):
# TabPFN imports with this torch; every baseline generator fits and samples
RUN --mount=type=bind,source=.,target=/src,rw \
    cd /src \
 && /opt/syncare_env/bin/python check_tabpfn.py --import-only \
 && CTABGANPLUS_DIR=/opt/CTAB-GAN-Plus TMPDIR=/tmp /opt/gen_env/bin/python gen_baselines.py --check

# Mount points for folders that HPC sites bind into every container (/scratch, /g, /jobfs, /apps,
# /opt/nci).  Singularity can usually create them itself; with them in the image the binds also work
# where it cannot.  Empty folders, last, so the layers above stay cached.
RUN mkdir -p /scratch /g /jobfs /apps /opt/nci

ENV PATH=/opt/syncare_env/bin:$PATH \
    PYTHON=/opt/syncare_env/bin/python \
    GEN_PYTHON=/opt/gen_env/bin/python \
    CTABGANPLUS_DIR=/opt/CTAB-GAN-Plus \
    SYNCARE_CONTAINER=1
LABEL org.opencontainers.image.title="SynCARE environments" \
      org.opencontainers.image.description="main (torch 2.8.0+cu126, tabpfn 10.2.0) and generator (synthcity, SDV) environments of SynCARE"
CMD ["bash"]
