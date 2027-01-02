# Kaggle Runbook — RTX PRO 6000 (Blackwell) & Tesla T4 ×2 (F-21)

This guide defines the single Kaggle-only Python environment shared across both
Kaggle accelerators (**RTX PRO 6000 Blackwell** and **Tesla T4 ×2**) with
**Internet OFF** during training.

> **Local laptops are unaffected.** Members running on 4–8 GB local GPUs
> continue to use [`requirements-lock.txt`](../requirements-lock.txt) (PyTorch
> 2.6 + CUDA 12.4) unchanged.

---

## 1. Why a separate Kaggle lock file is needed

| Accelerator | Architecture / CC | VRAM | PyTorch + CUDA stack |
|---|---|---|---|
| **NVIDIA RTX PRO 6000** (Kaggle) | Blackwell (`sm_120`) | 96 GB | `torch==2.11.0+cu130` / CUDA 13.0 (`requirements-lock-kaggle.txt`) |
| **NVIDIA Tesla T4 ×2** (Kaggle) | Turing (`sm_75`) | 2 × 16 GB | `torch==2.11.0+cu130` / CUDA 13.0 (`requirements-lock-kaggle.txt`) |
| Local laptops (RTX 4060 / 3050 / 1650) | Ada / Ampere / Turing | 4–8 GB | `torch==2.6.0+cu124` (`requirements-lock.txt`, unchanged) |

PyTorch 2.6 (`cu124`) does not ship `sm_120` kernels for Blackwell GPUs; Blackwell
requires PyTorch ≥ 2.7 with CUDA ≥ 12.8. The current Kaggle GPU image (Python
3.13.16) preinstalls **PyTorch 2.11.0+cu130 (CUDA 13.0)** along with all
required runtime libraries (`torchvision`, `numpy`, `PyYAML`, `matplotlib`,
`opencv-python==4.14.0.94`, `pillow`, `scipy`, `scikit-image`, `scikit-learn`,
`tqdm`, `h5py`, `pytest`), which supports both `sm_120` and `sm_75` out of the
box with **Internet OFF** — no large offline wheelhouse dataset is needed.

---

## 2. Kaggle Datasets to attach

Attach these **Private** Kaggle Datasets to your notebook:

1. **Code archive (`palmrec-code`)** — built from a **Git commit** via
   `git archive` (never the dirty working tree) so uncommitted/untracked files
   are never packed and every run records `COMMIT.txt` (full hash, commit date,
   and whether it is in `origin/main`):

   ```bash
   # Standard re-implementation runs (F-06, F-09, F-11, ...)
   python scripts/kaggle_pack.py --ref HEAD --out palmrec-code.tar.gz

   # When third_party/ pinned submodules + patches are also needed (e.g. F-10)
   python scripts/kaggle_pack.py --ref HEAD --include-third-party --out palmrec-code.tar.gz
   ```

   Upload `palmrec-code.tar.gz` as a Private Kaggle Dataset (`palmrec-code`).
   Kaggle automatically extracts `.tar.gz` uploads into a directory under
   `/kaggle/input/...`; the setup cell below handles both extracted directories
   and raw `.tar.gz` archives.

2. **Shared private biometric datasets (created and shared by M1):**
   * `palmrec-data-tongji` → linked to `data/tongji`
   * `palmrec-data-11khands-roi` → linked to `data/11khands`

   Use these shared private copies directly — do not upload duplicate copies.

---

## 3. Kaggle setup & verification cell (Internet OFF)

The code runs from **`/tmp/palmrec`**; **`/kaggle/working`** keeps only
`results/`, `checkpoints/`, `COMMIT.txt`, and `gpu_info.txt` (matching the
project config paths `results/` and `checkpoints/`).

Set **Accelerator** to **GPU T4 x2** or **RTX PRO 6000**, turn **Internet OFF**,
attach `palmrec-code`, `palmrec-data-tongji`, and `palmrec-data-11khands-roi`,
and run this cell:

```python
import os
import shutil
import subprocess
from pathlib import Path

INPUT = Path("/kaggle/input")

def find_code_root() -> Path:
    for marker in ("COMMIT.txt", "pyproject.toml"):
        hits = sorted(INPUT.glob(f"datasets/*/*/{marker}")) + sorted(INPUT.glob(f"*/{marker}"))
        if hits:
            return hits[0].parent
    tars = (
        sorted(INPUT.glob("datasets/*/*/palmrec-code*.tar.gz"))
        + sorted(INPUT.glob("*/palmrec-code*.tar.gz"))
    )
    if tars:
        return tars[0].parent
    raise FileNotFoundError("Could not locate palmrec code under /kaggle/input")

def find_dataset(slug: str) -> Path | None:
    hits = sorted(INPUT.glob(f"datasets/*/{slug}")) + sorted(INPUT.glob(slug))
    return hits[0] if hits else None

CODE_SRC = find_code_root()
WORK = Path("/tmp/palmrec")
OUT_ROOT = Path("/kaggle/working")

# 1) Copy or unpack committed code into /tmp/palmrec
if WORK.exists():
    shutil.rmtree(WORK)
tar_files = list(CODE_SRC.glob("*.tar.gz"))
if tar_files:
    WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tar_files[0]), "-C", str(WORK)], check=True)
else:
    shutil.copytree(CODE_SRC, WORK)

# 2) Link shared private datasets to data/tongji and data/11khands
(WORK / "data").mkdir(exist_ok=True)
for ds_name, target in [
    ("palmrec-data-tongji", WORK / "data" / "tongji"),
    ("palmrec-data-11khands-roi", WORK / "data" / "11khands"),
]:
    src = find_dataset(ds_name)
    if src is None:
        continue
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(src)

# 3) Keep only results/, checkpoints/, COMMIT.txt, and gpu_info.txt in /kaggle/working
for folder in ("results", "checkpoints"):
    dst = OUT_ROOT / folder
    dst.mkdir(parents=True, exist_ok=True)
    link = WORK / folder
    if link.exists() or link.is_symlink():
        if link.is_symlink() or link.is_file():
            link.unlink()
        else:
            shutil.rmtree(link)
    link.symlink_to(dst)

if (WORK / "COMMIT.txt").is_file():
    shutil.copy2(WORK / "COMMIT.txt", OUT_ROOT / "COMMIT.txt")

os.chdir(WORK)

# 4) Install palmrec editable completely offline (uses preinstalled cu130 stack)
subprocess.run(
    ["pip", "install", "--quiet", "--no-deps", "--no-build-isolation", "-e", "."],
    check=True,
)

# 5) Verify every GPU + single-GPU dummy benchmark (one GPU per process; no DataParallel)
res = subprocess.run(
    [
        "python", "scripts/kaggle_pack.py",
        "--verify", "--bench",
        "--gpu", "0",
        "--batch-size", "1024",
        "--image-size", "128",
        "--channels", "1",
    ],
    check=True,
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(res.stdout)
(OUT_ROOT / "gpu_info.txt").write_text(res.stdout, encoding="utf-8")
```

### Optional: applying `third_party/` patches (when packed with `--include-third-party`, e.g. F-10)

```python
# Apply pinned upstream patches inside /tmp/palmrec
subprocess.run(
    ["git", "apply", "../patches/co3net-torchvision-interpolation.patch"],
    cwd=WORK / "third_party" / "CO3Net",
    check=True,
)
subprocess.run(
    ["git", "apply", "../patches/ccnet-worktree-compatibility.patch"],
    cwd=WORK / "third_party" / "CCNet",
    check=True,
)
```

---

## 4. Verification results (Issue #74)

> **Note on benchmark memory:** the `--bench` step uses a lightweight 3-layer
> dummy CNN to verify CUDA/cuDNN forward + backward execution at
> `(1024, 1, 128, 128)` on **one GPU per process** (we run one seed per T4, not
> `DataParallel`). Its peak VRAM is **not** the memory footprint of CO3Net or
> CCNet.

| Accelerator | Runner | Python / PyTorch / CUDA | GPU check (`--verify`) | Dummy fwd+bwd (`batch=1024`, `1×128×128`, 1 GPU) | Dummy peak VRAM (not CO3Net/CCNet) | Status |
|---|---|---|---|---|---|---|
| **Tesla T4 ×2** (2 × 14.6 GiB, `sm_75`) | M4 `@zeepaulus` | `3.13.16` / `2.11.0+cu130` / `13.0` | `gpu 0: Tesla T4 cc=7.5 ok`; `gpu 1: Tesla T4 cc=7.5 ok` | `91.05 ms/step` (`11,247 img/s`, fp32) | `2.08 GiB` alloc / `2.98 GiB` res | Verified (2027-01-02) |
| **RTX PRO 6000 Blackwell** (95.0 GiB, `sm_120`, driver `580.178.04`) | M1 `@nvhungus` | `3.13.16` / `2.11.0+cu130` / `13.0` | `gpu 0: NVIDIA RTX PRO 6000 Blackwell Server Edition cc=12.0 ok` | `16.19 ms/step` (`63,262 img/s`, fp32) | `2.08 GiB` (`2134.2 MiB`) alloc / `3.20 GiB` (`3278.0 MiB`) res | Verified (2027-01-02) |

---

## 5. Session checkpoints & privacy rules

* **Resume across sessions:** Kaggle GPU sessions cap at 12 hours. Because
  `/tmp/palmrec/results` and `/tmp/palmrec/checkpoints` symlink to
  `/kaggle/working/results` and `/kaggle/working/checkpoints`, all runs write
  directly to the standard config paths (`results/`, `checkpoints/`) alongside
  `COMMIT.txt` and `gpu_info.txt`. Save or download the `/kaggle/working` output
  before the session expires.
* **Privacy:** Keep all biometric datasets (`palmrec-data-tongji`,
  `palmrec-data-11khands-roi`) and trained checkpoints **Private**. Only small
  metric files (`metrics.json`, `.csv`, plots) are committed to `results/`.
