# Kaggle Runbook — RTX PRO 6000 (Blackwell) & Tesla T4 ×2 (F-21)

This guide defines the single Kaggle-only Python environment shared across both
Kaggle accelerators (**RTX PRO 6000 Blackwell** and **Tesla T4 ×2**) with
**Internet OFF** during training.

> **Local laptops are unaffected.** Members running on 4–8 GB local GPUs
> continue to use [`requirements-lock.txt`](../requirements-lock.txt) (PyTorch
> 2.6 + CUDA 12.4) unchanged.

---

## 1. Why a separate Kaggle lock file is needed

| Accelerator | Architecture / CC | VRAM | PyTorch + CUDA wheel |
|---|---|---|---|
| **NVIDIA RTX PRO 6000** (Kaggle) | Blackwell (`sm_120`) | 96 GB | `torch>=2.7` + `cu128` (`requirements-lock-kaggle.txt`) |
| **NVIDIA Tesla T4 ×2** (Kaggle) | Turing (`sm_75`) | 2 × 16 GB | `torch>=2.7` + `cu128` (`requirements-lock-kaggle.txt`) |
| Local laptops (RTX 4060 / 3050 / 1650) | Ada / Ampere / Turing | 4–8 GB | `torch==2.6.0+cu124` (`requirements-lock.txt`, unchanged) |

PyTorch 2.6 (`cu124`) does not ship `sm_120` kernels for Blackwell GPUs.
PyTorch 2.7.1 built with CUDA 12.8 (`cu128`) supports both `sm_120` (RTX PRO
6000) and `sm_75` (Tesla T4), allowing the team to share one Kaggle wheelhouse.

---

## 2. Prepare Private Kaggle Datasets (one-time)

Because training notebooks run with **Internet OFF**, mount three **Private**
Kaggle Datasets:

1. **Code archive (`palmrec-code`)** — generated locally with
   `scripts/kaggle_pack.py` (excludes `data/`, `checkpoints/`, `results/`,
   `third_party/`, `.git/`, `.env*`, images, and weights):

   ```bash
   python scripts/kaggle_pack.py --out palmrec-code.tar.gz
   ```

2. **Offline wheelhouse (`palmrec-wheels-cu128`)** — built once on a Linux x86_64
   machine (or a temporary Kaggle notebook with Internet ON matching the Kaggle
   Python version, typically 3.10 or 3.11):

   ```bash
   mkdir -p wheelhouse
   pip download \
     --extra-index-url https://download.pytorch.org/whl/cu128 \
     -r requirements-lock-kaggle.txt \
     -d wheelhouse/
   ```

   Upload `wheelhouse/` as a Private Kaggle Dataset (e.g., `palmrec-wheels-cu128`).

3. **Biometric dataset (`tongji-roi-private`)** — each member uploads their own
   **Private** copy of the Tongji ROI archive (never public; never shared on
   public links).

---

## 3. Kaggle setup & verification cell (Internet OFF)

Attach the three Private datasets above, set **Accelerator** to either
**GPU T4 x2** or **RTX PRO 6000**, turn **Internet OFF**, and run this cell:

```python
import os
import subprocess
from pathlib import Path

WORK = Path("/kaggle/working/repo")
WORK.mkdir(parents=True, exist_ok=True)

# 1) Unpack repository code
CODE_TAR = "/kaggle/input/palmrec-code/palmrec-code.tar.gz"
subprocess.run(["tar", "-xzf", CODE_TAR, "-C", str(WORK)], check=True)
os.chdir(WORK)

# 2) Install PyTorch >= 2.7 + CUDA 12.8 and pinned deps offline (Internet OFF)
WHEELHOUSE = "/kaggle/input/palmrec-wheels-cu128"
subprocess.run(
    [
        "pip", "install", "--quiet", "--no-index",
        "--find-links", WHEELHOUSE,
        "-r", "requirements-lock-kaggle.txt",
    ],
    check=True,
)
subprocess.run(
    ["pip", "install", "--quiet", "--no-deps", "--no-build-isolation", "-e", "."],
    check=True,
)

# 3) Verify GPUs + run dummy forward/backward benchmark at batch 1024, 1x128x128
subprocess.run(
    [
        "python", "scripts/kaggle_pack.py",
        "--verify", "--bench",
        "--batch-size", "1024",
        "--image-size", "128",
        "--channels", "1",
    ],
    check=True,
)
```

> **Quick check with Internet ON (only when testing before creating the
> wheelhouse):** replace step 2 with
> `pip install --quiet -r requirements-lock-kaggle.txt`.

---

## 4. Verification results (Issue #74)

Paste the exact output of the setup cell above into Issue #74 and record the
summary row here and in [`docs/environment.md`](environment.md) §6.

| Accelerator | Runner | PyTorch / CUDA | GPU check (`--verify`) | Dummy fwd+bwd (`batch=1024`, `1×128×128`) | Peak GPU memory | Status |
|---|---|---|---|---|---|---|
| **Tesla T4 ×2** (2 × 16 GB) | M4 `@zeepaulus` | _pending Kaggle run_ | _pending_ | _pending_ | _pending_ | Pending |
| **RTX PRO 6000** (96 GB, `sm_120`) | M1 `@nvhungus` | _pending Kaggle run_ | _pending_ | _pending_ | _pending_ | Pending |

---

## 5. Session checkpoints & privacy rules

* **Resume across sessions:** Kaggle GPU sessions cap at 12 hours. Save
  checkpoints (`latest.pt`, `best.pt`) and metrics (`metrics.json`) to
  `/kaggle/working/outputs/<run_name>/` and download or save them as a Private
  Kaggle Notebook Output version before the session expires.
* **Privacy:** Keep all biometric datasets (`tongji`, `11khands`) and trained
  checkpoints **Private**. Only small metric files (`metrics.json`, `.csv`,
  plots) are committed to `results/`.
