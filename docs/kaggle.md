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
`opencv`, `pillow`, `scipy`, `scikit-image`, `scikit-learn`, `tqdm`, `h5py`,
`pytest`), which supports both `sm_120` and `sm_75` out of the box with
**Internet OFF** — no large offline wheelhouse dataset is needed.

---

## 2. Prepare Private Kaggle Datasets (one-time)

Attach two **Private** Kaggle Datasets to your notebook:

1. **Code archive (`palmrec-code`)** — generated locally with
   `scripts/kaggle_pack.py` (excludes `data/`, `checkpoints/`, `results/`,
   `third_party/`, `.git/`, `.env*`, images, and weights):

   ```bash
   python scripts/kaggle_pack.py --out palmrec-code.tar.gz
   ```

   Upload `palmrec-code.tar.gz` as a **Private** Kaggle Dataset (`palmrec-code`).
   Note that Kaggle automatically extracts `.tar.gz` uploads into a directory
   under `/kaggle/input/...`; the setup cell below handles both extracted
   directories and raw `.tar.gz` archives.

2. **Biometric dataset (`tongji-roi-private`)** — each member uploads their own
   **Private** copy of the Tongji ROI archive (never public; never shared on
   public links).

*(Optional fallback: if a future Kaggle image ever downgrades PyTorch below 2.7
or omits a dependency, download Linux wheels once with Internet ON via
`pip download -r requirements-lock-kaggle.txt -d /kaggle/working/wheelhouse`,
save as a Private Dataset, and install with `--no-index --find-links`.)*

---

## 3. Kaggle setup & verification cell (Internet OFF)

Attach `palmrec-code` (and your private biometric dataset when training), set
**Accelerator** to **GPU T4 x2** or **RTX PRO 6000**, turn **Internet OFF**,
update `CODE_SRC` to match your Kaggle Input path, and run this cell:

```python
import os
import shutil
import subprocess
from pathlib import Path

# Update this path to match your Kaggle Input sidebar
CODE_SRC = Path("/kaggle/input/palmrec-code")
WORK = Path("/kaggle/working/repo")

# 1) Copy or unpack repository code into /kaggle/working/repo
if WORK.exists():
    shutil.rmtree(WORK)
tar_files = list(CODE_SRC.glob("*.tar.gz"))
if tar_files:
    WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tar_files[0]), "-C", str(WORK)], check=True)
else:
    shutil.copytree(CODE_SRC, WORK)
os.chdir(WORK)

# 2) Install palmrec in editable mode completely offline (uses preinstalled cu130 stack)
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

---

## 4. Verification results (Issue #74)

Exact output of the setup cell above (Internet OFF), mirrored in
[`docs/environment.md`](environment.md) §6:

| Accelerator | Runner | Python / PyTorch / CUDA | GPU check (`--verify`) | Dummy fwd+bwd (`batch=1024`, `1×128×128`) | Peak GPU memory (allocated / reserved) | Status |
|---|---|---|---|---|---|---|
| **Tesla T4 ×2** (2 × 14.6 GiB, `sm_75`) | M4 `@zeepaulus` | `3.13.16` / `2.11.0+cu130` / `13.0` | `gpu 0: Tesla T4 cc=7.5 ok`; `gpu 1: Tesla T4 cc=7.5 ok` | `54.94 ms/step` (`18,640 img/s`, 2 GPUs, fp32) | `gpu 0`: `1.09 GiB` / `1.53 GiB`; `gpu 1`: `1.06 GiB` / `1.49 GiB` | Verified (2027-01-02) |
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
