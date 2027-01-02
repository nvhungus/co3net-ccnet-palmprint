# Environment & Hardware Specification (S2-13)

This document records the team's Python/PyTorch/CUDA environment, per-member
hardware inventory, compatibility findings for the official `third_party/`
code, and the fallback plan if local GPU resources are insufficient. It is
the source for the **environment / changes vs. papers / risks** parts of the
Seminar 2 report (§2 and §4).

---

## 1. Team hardware & GPU inventory

Hardware reported by all 6 members on Issue #14 (and team chat for M2).
M1's Kaggle **RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7)** is the
team's primary training GPU (`batch_size=1024` uses ~11.2 GB VRAM, see
`docs/run_reports/original_co3net.md`); local 4–8 GB laptop GPUs are used for
development and smoke tests, and Kaggle T4 (16 GB) serves as cloud fallback.

| ID | Member | GitHub | OS | GPU + VRAM | CUDA Driver | Colab / Kaggle |
|---|---|---|---|---|---|---|
| M1 | Nguyễn Việt Hùng | `@nvhungus` | Windows 11 Home (local) | NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM) + AMD Radeon integrated | 616.56 (CUDA 12.x capable) | Yes — Kaggle: RTX PRO 6000 Blackwell (96 GB, main training GPU) & Tesla T4 (16 GB) |
| M2 | Nguyễn Ngọc Khoa | `@khoaoe` | Cloud (Kaggle) | Kaggle Tesla T4 (16 GB VRAM) | Kaggle runtime (CUDA 12.x) | Yes (Kaggle T4) |
| M3 | Trần Hoàng Gia Bảo | `@trhgbao` | Windows 11 | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM) | 551.23 (CUDA 12.4) | Yes — Kaggle (T4, used for S2-02); Colab not used yet |
| M4 | Bùi Duy Bảo | `@zeepaulus` | Windows 11 | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) | 591.44 (CUDA 12.x capable) | Yes (Colab & Kaggle) |
| M5 | Chung Tín Đạt | `@ChungDat` | CachyOS x86_64 | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) | 620.85.02 | Yes (Colab & Kaggle) |
| M6 | Tống Thanh Phúc | `@fuxi611` | Windows 11 Home Single Language | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) + AMD Radeon 680M integrated | 596.49 (CUDA 13.2) | Yes (Colab & Kaggle, free accounts) |

---

## 2. Chosen software stack & rationale

| Component | Official papers / repos | Our team standard | Rationale |
|---|---|---|---|
| Python | 3.7–3.8 (circa 2022) | **3.10** (verified on `3.10.22`) | Matches `pyproject.toml` (`>=3.9`), supported by PyTorch 2.x and `ruff` |
| PyTorch / torchvision | PyTorch `1.10` + CUDA `11.3` | **PyTorch `2.6.0+cu124` / torchvision `0.21.0+cu124`** (CUDA `12.4`; CPU wheel for non-GPU dev/tests) | PyTorch 1.10 + CUDA 11.3 wheels do not support Ada Lovelace (RTX 40-series, compute capability 8.9) and are incompatible with modern CUDA 12 drivers / Colab / Kaggle |
| Core libraries | `third_party/*/requirements.txt` | `requirements.txt` + `requirements-lock.txt` | Drops unused visualization/logging deps (`visdom`, `tensorboardX`, `torchsummary`); keeps `scipy`, `scikit-learn`, and `h5py` needed to run the official CCNet/CO3Net code (aligned with PR #41); adds `pyyaml`, `pytest`, `ruff==0.15.1`, `pre-commit`, `wandb` |

### Generating and verifying the lock file

Generated from a clean `palmrec` conda environment (`Python 3.10.22`,
`torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, CUDA `12.4` verified active
on RTX 4060 Laptop GPU) after installing `requirements.txt` and `pip install -e .`
(removing the local editable `-e ...#egg=palmrec` line):

```bash
pip freeze > requirements-lock.txt
python -m ruff check .      # All checks passed!
python -m pytest -q         # 47 passed
```

---

## 3. Compatibility audit of `third_party/` official code

Both `third_party/CO3Net/requirements.txt` and `third_party/CCNet/requirements.txt`
are identical and list:

```text
scipy, matplotlib, visdom, torchsummary, tensorboardX,
opencv-python-headless, opencv-contrib-python-headless, scikit-learn, h5py
```

Auditing the pinned submodules (`CO3Net` `7ba64943`, `CCNet` `9f1d83df`) for
running under **Python 3.10 + PyTorch 2.x** (coordinate with `#3` and `#4`):

1. **`torchvision` breaking change (`models/dataset.py` L95–96 in both repos):**
   `T.RandomRotation(degrees=10, resample=Image.BICUBIC, ...)` raises
   `TypeError: RandomRotation.__init__() got an unexpected keyword argument 'resample'`
   in torchvision ≥ 0.14 (parameter renamed to `interpolation=T.InterpolationMode.BICUBIC`).
   Needs a minimal patch in `third_party/patches/` for S2-02 / S2-03.
2. **CLI argument type bug (`train.py` L315–316 in CO3Net, L316–317 in CCNet):**
   `--test_interval` and `--save_interval` are declared with `type=str` while
   defaults are ints (`1000`, `500`), causing `TypeError` on `epoch % args.test_interval`
   if overridden from the CLI.
3. **Upstream package dependencies:** `visdom`, `tensorboardX`, and `torchsummary`
   are not required by our re-implementation (`src/palmrec/`). `h5py`,
   `scikit-learn`, and `scipy` are needed when running the official CCNet /
   CO3Net scripts (`S2-02`, `S2-03`; `h5py` and `scikit-learn` are added to
   `requirements.txt` in PR #41).
4. **Python 3.10 `SyntaxWarning` (`models/dataset.py` L27):** `if c is not 1:`
   emits a `SyntaxWarning` (harmless at runtime; should be `!=` in our own code).
5. **Windows Smart App Control:** Always invoke tools via `python -m pytest`,
   `python -m ruff`, and `python -m pre_commit` (see `CONTRIBUTING.md` §1).

---

## 4. Changes vs. papers (input for Seminar 2 report §2)

* **PyTorch 2.x + CUDA 12.x** instead of PyTorch 1.10 + CUDA 11.3 (required for
  modern GPUs and cloud runtimes; numerical impact is negligible).
* **Deterministic seeding** (`seed=42` for dev; `0, 1, 2` for final mean ± std;
  `cudnn.deterministic=True`) — the official scripts set no random seed.
* **Batch size / epoch budget** adjusted to available VRAM when needed (see §5);
  all deviations are recorded in the corresponding `configs/*.yaml`.

---

## 5. GPU fallback plan (input for Seminar 2 report §4 — Risks)

The official default `batch_size=1024` with 128 × 128 single-channel ROIs and
two views per sample (`2048` forward passes per step) can exceed 8 GB VRAM on
laptop GPUs (e.g. RTX 4060 8 GB).

| Tier | Environment | VRAM | Plan / Mitigation |
|---|---|---|---|
| **Primary (local)** | Member GPU (e.g. RTX 4060 8 GB) | 8 GB | Use `batch_size: 256` or `512` (or gradient accumulation to match effective batch 1024); enable AMP (`torch.amp.autocast`) if verified not to alter EER; save checkpoints to local `checkpoints/` |
| **Cloud fallback 1** | **Kaggle Notebooks** (2× T4 16 GB or P100 16 GB, 30 h/week GPU quota) | 16 GB | Supports `batch_size: 512–1024`; mount Tongji ROI (98 MB) privately per user (never public Kaggle dataset); download `metrics.json` & plots, save weights to team Drive |
| **Cloud fallback 2** | **Google Colab** (T4 15 GB) | 15 GB | Use for shorter runs / ablations with checkpoints synced to personal Google Drive to survive session disconnects |
| **CPU-only members** | Any laptop (no GPU) | — | Run development, `python -m ruff check .`, and `python -m pytest` (all unit tests use tiny synthetic tensors and require no GPU) |

---

## 6. Kaggle RTX PRO 6000 (Blackwell) and T4 ×2 environment (F-21)

For full Final Project training on Kaggle, the RTX PRO 6000 Blackwell GPU
(`sm_120`, 96 GB VRAM) requires **PyTorch ≥ 2.7 + CUDA ≥ 12.8**;
`requirements-lock.txt` (`torch==2.6.0+cu124`) cannot execute on `sm_120`.
The current Kaggle GPU image (Python 3.13.16) preinstalls **PyTorch
2.11.0+cu130 (CUDA 13.0)** and all required runtime libraries, supporting both
Blackwell (`sm_120`) and Tesla T4 (`sm_75`) with **Internet OFF**:

* **Kaggle lock file:** [`requirements-lock-kaggle.txt`](../requirements-lock-kaggle.txt)
  (`torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`, and the exact runtime
  package versions verified on Kaggle with Internet OFF).
* **Local laptops (4–8 GB VRAM):** continue using [`requirements-lock.txt`](../requirements-lock.txt)
  (`torch==2.6.0+cu124`) **unchanged**.
* **Runbook & verification script:** [`docs/kaggle.md`](kaggle.md) and
  [`scripts/kaggle_pack.py`](../scripts/kaggle_pack.py) (`--ref HEAD --out`,
  `--include-third-party`, `--verify`, `--bench --gpu 0 --batch-size 1024`).
  Note: the dummy-CNN benchmark runs one GPU per process (no `DataParallel`; we
  run one seed per T4) and its peak VRAM is **not** the memory footprint of
  CO3Net or CCNet.

| Accelerator | Runner | PyTorch / CUDA | GPU check (`--verify`) | Dummy fwd+bwd (`1024`, `1×128×128`, 1 GPU) | Dummy peak VRAM (not CO3Net/CCNet) | Status |
|---|---|---|---|---|---|---|
| **Tesla T4 ×2** (2 × 14.6 GiB, `sm_75`) | M4 `@zeepaulus` | `2.11.0+cu130` / `13.0` | `gpu 0, 1: Tesla T4 cc=7.5 ok` | `91.05 ms/step` (`11,247 img/s`) | `2.08 GiB` alloc / `2.98 GiB` res | Verified (2027-01-02) |
| **RTX PRO 6000 Blackwell** (95.0 GiB, `sm_120`) | M1 `@nvhungus` | `2.11.0+cu130` / `13.0` | `gpu 0: RTX PRO 6000 Blackwell cc=12.0 ok` | `16.19 ms/step` (`63,262 img/s`) | `2.08 GiB` alloc / `3.20 GiB` res | Verified (2027-01-02) |
