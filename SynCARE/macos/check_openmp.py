"""One OpenMP runtime per process on a Mac (used by macos/setup_mac.sh and run_mac.sh check).

torch and scikit-learn ship their own copy of libomp.dylib; XGBoost and LightGBM load Homebrew's.
Two OpenMP runtimes in one process crash macOS processes at random with 'Segmentation fault: 11'
(pytorch/pytorch#121101); seen here on 5 Dec 2026 with torch 2.2.2 and XGBoost 2.1.4 in the
generator environment.  setup_mac.sh therefore links every bundled copy to Homebrew's libomp.

This script checks the result in one process of the environment that runs it:
  1. no bundled libomp.dylib left in site-packages (each must be a link to Homebrew's);
  2. it imports the OpenMP users of the environment in the order given, runs each on 2 threads,
     then counts the OpenMP runtimes loaded (threadpoolctl).

    python -X faulthandler macos/check_openmp.py torch-first [MODULE ...]
    python -X faulthandler macos/check_openmp.py torch-last  [MODULE ...]

MODULE: more modules to import after torch (the generator environment: synthcity sdv).
Exit 0: one runtime, every library ran.  Exit 1: a bundled copy or a second runtime (listed).
A crash ends the process; -X faulthandler prints the Python stack, and the last 'step' line
says which step it was.  Elsewhere than macOS the runtimes are listed, never counted as an error.
"""
import importlib
import importlib.util
import os
import sys
import sysconfig
import warnings

warnings.filterwarnings("ignore")
MAC = sys.platform == "darwin"
TAG = "[check_openmp]"


def step(msg):
    print(f"{TAG}   step: {msg}", flush=True)


def bundled_copies():
    """libomp.dylib files in site-packages that are not links (a package's own runtime)."""
    sp = sysconfig.get_paths()["purelib"]
    out = []
    for root, _dirs, files in os.walk(sp):
        for f in files:
            if f == "libomp.dylib":
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    out.append(os.path.relpath(p, sp))
    return sorted(out)


def main(argv):
    order = argv[1] if len(argv) > 1 else "torch-first"
    if order not in ("torch-first", "torch-last"):
        sys.exit(f"{TAG} usage: check_openmp.py torch-first|torch-last [MODULE ...]")
    extra = argv[2:]
    bad = 0

    left = bundled_copies()
    if left and MAC:
        print(f"{TAG} bundled OpenMP runtimes not linked to Homebrew's libomp: {', '.join(left)}")
        print(f"{TAG}   fix: bash macos/setup_mac.sh   (links them; a reinstall of torch or scikit-learn")
        print(f"{TAG}   puts the copy back)")
        bad = 1

    users = [m for m in ("xgboost", "lightgbm", "sklearn") if importlib.util.find_spec(m)]
    names = ["torch"] + extra + users if order == "torch-first" else users + ["torch"] + extra
    mods = {}
    for m in names:
        step(f"import {m}")
        mods[m] = importlib.import_module(m)
        if m == "sklearn":                  # its OpenMP modules load its libomp at import
            importlib.import_module("sklearn.cluster")
            importlib.import_module("sklearn.ensemble")

    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    y = X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=2000)

    torch = mods["torch"]
    torch.set_num_threads(2)
    a = torch.randn(400, 400)
    step("torch: matrix product on 2 threads")
    float((a @ a).sum())
    if "xgboost" in mods:
        step("XGBoost: fit on 2 threads")
        mods["xgboost"].XGBRegressor(n_estimators=30, max_depth=4, n_jobs=2).fit(X, y)
    if "lightgbm" in mods:
        step("LightGBM: fit on 2 threads")
        mods["lightgbm"].LGBMRegressor(n_estimators=30, n_jobs=2, verbose=-1).fit(X, y)
    if "sklearn" in mods:
        step("scikit-learn: HistGradientBoosting and KMeans (both OpenMP)")
        from sklearn.cluster import KMeans
        from sklearn.ensemble import HistGradientBoostingRegressor
        HistGradientBoostingRegressor(max_iter=30).fit(X, y)
        KMeans(n_clusters=3, n_init=2, random_state=0).fit(X)
    step("torch again, after the others")
    float((a @ a).sum())

    from threadpoolctl import threadpool_info
    omp = [i for i in threadpool_info() if i.get("user_api") == "openmp"]
    paths = [i.get("filepath", "?") for i in omp]
    for p in paths:
        real = os.path.realpath(p)
        print(f"{TAG}   loaded: {p}" + (f"  ->  {real}" if real != p else ""))
    ran = ", ".join(names)
    if MAC and len(paths) > 1:
        print(f"{TAG} RESULT FAIL: {len(paths)} OpenMP runtimes in one process ({ran}); macOS crashes at random:")
        print(f"{TAG}   run  bash macos/setup_mac.sh  again (it links the bundled copies to Homebrew's libomp)")
        bad = 1
    elif MAC:
        where = os.path.realpath(paths[0]) if paths else "none loaded"
        print(f"{TAG} RESULT {'FAIL' if bad else 'ok'}: one OpenMP runtime ({where}); {ran} ran on 2 threads")
    else:
        print(f"{TAG} RESULT ok: {len(paths)} OpenMP runtime(s); {ran} ran on 2 threads "
              f"(not macOS: each copy is kept apart here, so only macOS counts them)")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv))
