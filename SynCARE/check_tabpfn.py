"""
check_tabpfn.py  —  can TabPFN run here?  The environment, the checkpoint, a small fit.

Run before the pipeline (on a cluster: on a login node, and again at the start of the GPU job):
    python check_tabpfn.py                  # environment + checkpoint + a fit on 60 random rows (CPU)
    python check_tabpfn.py --import-only    # environment only: torch and tabpfn import (no checkpoint)
    python check_tabpfn.py --require-gpu    # ... and the job's GPU must run this torch build
    TABPFN_CKPT=/path/to/file python check_tabpfn.py

1. Environment: torch and tabpfn must import together.  tabpfn >= 9.2 (needed by the TabPFN
   v3.5 checkpoint) requires torch >= 2.5 and imports torch.nn.attention (torch >= 2.3) at
   start-up.  An environment whose torch was downgraded (synthcity, used only by the baseline
   generators, pins torch < 2.3) fails here with "No module named 'torch.nn.attention'".
2. Checkpoint: the file config.py finds, fitted offline on the CPU, so a wrong path or a
   checkpoint that does not match the installed tabpfn shows up here instead of inside a GPU job.
Exit code 0 = OK.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

import config                     # sets the environment variables tabpfn reads at import time

FIX = ("Fix: an environment with a torch build TabPFN can import: the SynCARE container "
       "(container/Dockerfile; container/build_on_mac.sh makes an Apptainer/Singularity file) or "
       "bash setup_main_env.sh.  synthcity pins torch < 2.3: it belongs only in the generator "
       "environment, never in the main one.")


def torch_line(torch):
    """torch version, CUDA build and the GPU architectures it has kernels for."""
    cuda = getattr(torch.version, "cuda", None)
    flags = ""
    if cuda:
        try:
            flags = torch._C._cuda_getArchFlags() or ""
        except Exception:                                             # noqa: BLE001
            flags = ""
    return cuda, flags, (f"torch  {torch.__version__}  (" + (f"CUDA {cuda}" if cuda else "CPU build")
                         + (f"; GPU kernels {flags}" if flags else "") + f")  {os.path.dirname(torch.__file__)}")


def check_environment(require_gpu):
    print(f"python {sys.version.split()[0]}  ({sys.executable})")
    try:
        import torch
    except Exception as ex:                                           # noqa: BLE001
        print(f"FAIL: torch does not import: {ex!r}")
        print("      " + FIX)
        return False
    cuda, flags, line = torch_line(torch)
    print(line)
    from importlib import metadata
    spec = importlib.util.find_spec("tabpfn")      # (the checkpoint folder ./tabpfn/ is no package)
    try:
        version = metadata.version("tabpfn")
    except metadata.PackageNotFoundError:
        version = None
    if spec is None or spec.origin is None or version is None:
        print("FAIL: tabpfn is not installed in this Python.")
        print("      " + FIX)
        return False
    need = [r.split(";")[0].replace(" ", "") for r in (metadata.requires("tabpfn") or [])
            if r.replace(" ", "").startswith("torch") and "extra" not in r]
    try:
        import tabpfn  # noqa: F401
    except Exception as ex:                                           # noqa: BLE001
        print(f"FAIL: tabpfn {version} is installed but does not import: {type(ex).__name__}: {ex}")
        print(f"      tabpfn {version} needs {', '.join(need) or 'a newer torch'}; this environment has torch "
              f"{torch.__version__}" + ("  (torch.nn.attention exists from torch 2.3 on: this torch is older "
                                        "than tabpfn needs)" if "torch.nn.attention" in str(ex) else ""))
        print("      " + FIX)
        return False
    print(f"tabpfn {version}  (needs {', '.join(need) or 'torch'}): imports")
    if require_gpu:
        if not torch.cuda.is_available():
            print("FAIL: no usable GPU (torch.cuda.is_available() is False): no GPU in this job, or the "
                  f"driver is too old for this torch build (CUDA {cuda or 'none'}).")
            print("      " + FIX)
            return False
        name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
        try:
            x = torch.ones(64, 64, device="cuda")
            float((x @ x).sum())
        except Exception as ex:                                       # noqa: BLE001
            print(f"FAIL: the GPU {name} (sm_{cap[0]}{cap[1]}) does not run this torch build: {ex}")
            print(f"      torch {torch.__version__} has kernels for: {flags or 'unknown'}.  Builds for CUDA 13 "
                  "(torch >= 2.11 from PyPI) have none for V100 (sm_70).  " + FIX)
            return False
        print(f"GPU    {name} (sm_{cap[0]}{cap[1]}): runs")
    return True


def main():
    ap = argparse.ArgumentParser(description="Can TabPFN run here? (environment, checkpoint, a small fit)")
    ap.add_argument("--import-only", action="store_true",
                    help="check the environment only (torch and tabpfn import), not the checkpoint")
    ap.add_argument("--require-gpu", action="store_true",
                    help="also require a GPU that runs this torch build (GPU jobs)")
    a = ap.parse_args()

    if not check_environment(a.require_gpu):
        sys.exit(1)
    if a.import_only:
        return

    print(f"checkpoint folders searched       : {config.TABPFN_CKPT_DIRS}")
    print(f"TABPFN_CKPT env                   : {os.environ.get('TABPFN_CKPT', '(not set)')}")
    print(f"checkpoint used                   : {config.TABPFN_CKPT}")
    if not config.TABPFN_CKPT:
        print("FAIL: no checkpoint file found. Put it in ./tabpfn/ (next to config.py) "
              "or export TABPFN_CKPT=/path/to/file")
        sys.exit(1)
    print(f"size                              : {os.path.getsize(config.TABPFN_CKPT) / 1e6:.0f} MB")

    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    kw = config.tabpfn_kwargs(0)
    kw["device"] = "cpu"
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    try:
        from tabpfn import TabPFNRegressor
        pred = TabPFNRegressor(**kw).fit(X[:50], y[:50]).predict(X[50:])
    except Exception as ex:                                           # noqa: BLE001
        print(f"FAIL: TabPFN could not load or run the checkpoint: {ex!r}")
        if config.TABPFN_CKPT.endswith(".safetensors"):
            print("      The v3.5 .safetensors checkpoint needs tabpfn >= 9.2 (it is in the model list of 9.2, 10.0 and 10.2);")
            print("      older versions read checkpoints with torch.load, which fails on this file.")
            print("      " + FIX)
        sys.exit(1)
    print(f"OK: TabPFN ran with this checkpoint (correlation on 10 held-out rows: "
          f"{np.corrcoef(pred, y[50:])[0, 1]:.2f})")


if __name__ == "__main__":
    main()
