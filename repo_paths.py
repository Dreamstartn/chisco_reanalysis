"""One place for every local path this repository needs.

Each value is looked up in this order:
  1. an environment variable of the same name (e.g. set CHISCO_RAW_ROOT=E:\\data\\chisco_raw);
  2. a line `NAME = value` in paths.local.cfg at the repository root
     (copy paths.example.cfg to paths.local.cfg and edit it; that file is git-ignored);
  3. the default below, under ./data/ inside the repository.

No script in this repository should hard-code a drive letter or a home folder: import from here.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
_CFG = REPO_ROOT / "paths.local.cfg"


def _read_cfg() -> dict[str, str]:
    out: dict[str, str] = {}
    if _CFG.exists():
        for line in _CFG.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


_cfg = _read_cfg()


def get(name: str, default) -> str:
    """Return the configured value of `name` as a string path."""
    return os.environ.get(name) or _cfg.get(name) or str(default)


# --- Chisco (OpenNeuro ds005170 v1.1.2) ------------------------------------
# Raw EDF tree: sub-XX/sub-XX_ses-YY_task-imagine_run-NNN_eeg.edf
CHISCO_RAW_ROOT = get("CHISCO_RAW_ROOT", REPO_ROOT / "data" / "chisco_raw")
# Authors' preprocessed epochs: sub-XX/sub-XX_task-imagine_run-NNN_eeg.pkl
CHISCO_PKL_ROOT = get("CHISCO_PKL_ROOT", REPO_ROOT / "data" / "chisco_pkl")
# Stage 1 feature/array cache (large; rebuilt by stage1_chisco/src/preprocess.py)
CHISCO_CACHE = get("CHISCO_CACHE", Path(CHISCO_PKL_ROOT) / "stage1_cache")

# --- COFETT (OpenNeuro ds006317 v1.1.1) ------------------------------------
COFETT_ROOT = get("COFETT_ROOT", REPO_ROOT / "data" / "cofett")
COFETT_CACHE = get("COFETT_CACHE", Path(COFETT_ROOT) / "stage2_cache")
COFETT_EMB_DIR = get("COFETT_EMB_DIR", Path(COFETT_ROOT) / "derivatives" / "p3")

# --- Models ----------------------------------------------------------------
# A local folder holding LaBSE, or the Hugging Face id (downloaded on first use).
LABSE_MODEL = get("LABSE_MODEL", "sentence-transformers/LaBSE")

# --- Optional --------------------------------------------------------------
# p2 confirmation runs copy every output here as well, if set (e.g. a synced folder).
OUTPUT_MIRROR = os.environ.get("OUTPUT_MIRROR") or _cfg.get("OUTPUT_MIRROR") or ""

if __name__ == "__main__":
    for k in ["CHISCO_RAW_ROOT", "CHISCO_PKL_ROOT", "CHISCO_CACHE", "COFETT_ROOT", "COFETT_CACHE",
              "COFETT_EMB_DIR", "LABSE_MODEL", "OUTPUT_MIRROR"]:
        v = globals()[k]
        flag = "" if (not v or k == "LABSE_MODEL" or os.path.exists(v)) else "   (not found)"
        print(f"{k:16s} {v}{flag}")
