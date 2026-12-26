# CO3Net & CCNet Palmprint Recognition — Reproduction

Reproduction (running the original code + re-implementing the core) of two
Gabor-based competitive networks for palmprint recognition, with the
**Fusion Code** method from the Handbook of Biometrics (Ch. 9) as a
hand-crafted baseline.

> Course: Biometrics (HCMUS) — Seminar 2 / Final project, Group 6.
> Status: **experimental setup stage** — see [Current status](#6-current-status-and-remaining-work).

---

## 1. Description and original papers

| | Paper | Official code |
|---|---|---|
| **CO3Net** | Z. Yang *et al.*, "CO3Net: Coordinate-aware contrastive competitive neural network for palmprint recognition," *IEEE Trans. Instrum. Meas.*, vol. 72, 2023, Art. no. 2514114, doi: [10.1109/TIM.2023.3276506](https://doi.org/10.1109/TIM.2023.3276506) | [Zi-YuanYang/CO3Net](https://github.com/Zi-YuanYang/CO3Net) |
| **CCNet** | Z. Yang *et al.*, "Comprehensive competition mechanism in palmprint recognition," *IEEE Trans. Inf. Forensics Security*, vol. 18, pp. 5160–5170, 2023, doi: [10.1109/TIFS.2023.3306104](https://doi.org/10.1109/TIFS.2023.3306104) | [Zi-YuanYang/CCNet](https://github.com/Zi-YuanYang/CCNet) |
| **Baseline** | G. Lu, D. Zhang, W. K. Kong, and M. Wong, "A palmprint authentication system," in *Handbook of Biometrics*, Springer, 2008, ch. 9, pp. 171–187, doi: [10.1007/978-0-387-71041-9_9](https://doi.org/10.1007/978-0-387-71041-9_9) | — (re-implemented here) |

Both networks share the same skeleton — learnable Gabor filters (LGF) →
softmax-based competition → feature concatenation → FC embedding, trained with
cross-entropy + supervised contrastive loss and matched by
`arccos(cos)/π`. CO3Net adds **coordinate attention**; CCNet adds a
**comprehensive competition block** (channel + spatial competition, SE) and
uses both 1st- and 2nd-order texture.

<details>
<summary>BibTeX</summary>

```bibtex
@article{yang2023co3net,
  author  = {Yang, Ziyuan and Xia, Wenjun and Qiao, Yifan and Lu, Zexin and Zhang, Bob and Leng, Lu and Zhang, Yi},
  title   = {{CO3Net}: Coordinate-Aware Contrastive Competitive Neural Network for Palmprint Recognition},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  volume  = {72},
  year    = {2023},
  note    = {Art. no. 2514114},
  doi     = {10.1109/TIM.2023.3276506}
}

@article{yang2023ccnet,
  author  = {Yang, Ziyuan and Huangfu, Huijie and Leng, Lu and Zhang, Bob and Teoh, Andrew Beng Jin and Zhang, Yi},
  title   = {Comprehensive Competition Mechanism in Palmprint Recognition},
  journal = {IEEE Transactions on Information Forensics and Security},
  volume  = {18},
  pages   = {5160--5170},
  year    = {2023},
  doi     = {10.1109/TIFS.2023.3306104}
}
```
</details>

### What is ours and what is inherited

| Path | Origin |
|---|---|
| `third_party/CO3Net/`, `third_party/CCNet/` | **Inherited.** Unmodified git submodules of the official repositories, pinned to a fixed commit. The upstream repositories have **no license file**; we only reference them and do not copy their code into our sources. |
| `third_party/patches/` | Ours. Minimal patches needed to run the original code (if any), documented one by one. |
| everything else (`src/`, `scripts/`, `baselines/`, `configs/`, `tests/`, `docs/`) | **Written by the group.** Where an AI tool was used it is declared in the report appendix. |

## 2. Repository structure

```
co3net-ccnet-palmprint/
├── README.md                 # this file
├── ASSIGNMENT.md             # who does what: tasks, owners, reviewers, timeline
├── CONTRIBUTING.md           # mandatory team rules: branches, commits, PRs, data
├── .github/                  # CI, CODEOWNERS, PR/issue templates, rule-check script
├── .pre-commit-config.yaml   # local guards (no commit on main, no data/weights/keys)
├── requirements.txt          # Python dependencies (PyTorch installed separately)
├── pyproject.toml            # makes `src/palmrec` installable (pip install -e .)
├── .env.example              # template for secrets (never commit the real .env)
├── configs/                  # YAML configs: hyper-parameters, data paths, seed
├── splits/                   # identity-disjoint train/val/test file lists (no images)
├── data/                     # raw datasets — git-ignored, only data/README.md is tracked
├── third_party/              # official code as git submodules (+ patches/)
├── src/palmrec/              # our shared package
│   ├── data/                 #   dataset loader, identity-disjoint splitting
│   ├── models/               #   gabor.py (shared LGF), co3net.py, ccnet.py
│   ├── losses.py             #   CE / ArcMargin + supervised contrastive loss
│   ├── matching.py           #   cosine -> arccos/pi distance
│   ├── metrics.py            #   EER, FAR/FRR, TAR@FAR, ROC/DET, d'
│   └── utils/                #   seeding, config loading
├── baselines/fusion_code/    # hand-crafted baseline (Handbook of Biometrics, ch. 9)
├── scripts/                  # CLI entry points: prepare data, make splits, train, evaluate, demo
├── results/                  # small CSV / plots only (no palm images, no weights)
├── docs/                     # code <-> paper mapping, run reports, AI-usage log
└── tests/                    # unit tests (pytest)
```

## 3. Installation

Requirements: **Python 3.10** (3.9–3.11 should work), a CUDA GPU for training
(see [`docs/environment.md`](docs/environment.md) for the team GPU inventory,
compatibility notes, and Colab/Kaggle fallback plan).

```bash
git clone --recursive https://github.com/nvhungus/co3net-ccnet-palmprint.git
cd co3net-ccnet-palmprint
# if you cloned without --recursive:
git submodule update --init --recursive

conda create -n palmrec python=3.10 -y
conda activate palmrec

# 1) PyTorch 2.x: pick the wheel matching your CUDA driver at https://pytorch.org/get-started/locally/
#    Example for CUDA 12.4 (or omit --index-url for CPU-only development/testing):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 2) project dependencies (or use `pip install -r requirements-lock.txt` once committed)
pip install -r requirements.txt
pip install -e .
python -m pre_commit install --hook-type pre-commit --hook-type commit-msg

python -m ruff check .
python -m pytest            # quick sanity check (CPU-only, synthetic tensors)
```

The official code was written for PyTorch 1.10 + CUDA 11.3. We use **PyTorch
2.x + CUDA 12.x** instead; this deviation and the `third_party/` compatibility
notes are documented in [`docs/environment.md`](docs/environment.md) and in §2
of the Seminar 2 report. After the clean environment is verified, freeze exact
versions with `pip freeze > requirements-lock.txt` and commit that file.

## 4. Data download and preparation

Biometric data is **never** committed. Tongji (the main dataset) and 11K Hands
(the second dataset, used for the cross-dataset test) are public downloads
from their official pages; IITD access was not granted. See
[`data/README.md`](data/README.md) for the access procedure, terms of use,
citations and expected folder layout of each dataset. Every member downloads
the data from the official source; we never share or re-upload copies.

```bash
# check that each dataset is in place (image counts)
python scripts/prepare_data.py --dataset tongji   --root data/tongji
python scripts/prepare_data.py --dataset 11khands --root data/11khands
```

The identity-disjoint train / val / test lists are **already committed** in
[`splits/`](splits/README.md) (60 / 20 / 20 % of subjects, seed 42). To
re-create them:

```bash
python scripts/prepare_data.py --dataset tongji --root data/tongji --write-list
python scripts/make_splits.py --list data/tongji_all.txt --out splits/tongji --seed 42
python scripts/prepare_data.py --dataset 11khands --root data/11khands --write-list
python scripts/make_splits.py --list data/11khands_all.txt --out splits/11khands --seed 42
# 11K Hands palm ROIs (F-18), then point the 11K splits to them (~2.5 min)
python scripts/extract_roi_11khands.py --root data/11khands --workers 6 --rewrite-splits splits/11khands
```

The committed 11K Hands splits already point to the ROIs; members who only
need the images run the last command **without** `--rewrite-splits`.

## 5. Planned commands (train / evaluate / demo)

All randomness is controlled by `seed` in the config (**default seed: 42**;
additional runs: 0, 1, 2 for mean ± std).

```bash
# --- our re-implementation ---
python scripts/train.py    --config configs/co3net_tongji.yaml
python scripts/train.py    --config configs/ccnet_tongji.yaml
python scripts/evaluate.py --scores results/co3net_tongji/scores_test.npz \
                           --threshold-from results/co3net_tongji/scores_val.npz \
                           --far 1e-3 1e-4 --plot results/co3net_tongji
python scripts/demo.py     --config configs/co3net_tongji.yaml --checkpoint <path>

# --- baseline ---
python baselines/fusion_code/fusion_code.py --root data/tongji

# --- original code (inside the submodules, see their README) ---
cd third_party/CO3Net
python train.py --id_num 600 --train_set_file <train.txt> --test_set_file <test.txt> \
                --des_path <checkpoint_dir> --path_rst <result_dir>
```

Experiment tracking with Weights & Biases is optional: run `wandb login`
once (the key stays on your machine), then set `wandb.enabled: true` in the
config.

## 6. Current status and remaining work

- [x] Repository skeleton, configs, seeding, evaluation metrics, identity-disjoint split tool
- [x] Team rules, task assignment, CI and code-owner reviews
- [x] Download Tongji (main dataset) and 11K Hands (second dataset); IITD access not granted
- [x] 11K Hands palm ROI extraction (F-18): 5,350 / 5,396 palmar images, FTE 0.85 % (`data/README.md`)
- [ ] Run the original CO3Net and CCNet code on Tongji (original protocol)
- [ ] Fill in the code ↔ paper mapping table ([`docs/code_paper_mapping.md`](docs/code_paper_mapping.md))
- [ ] Re-implement shared LGF, CO3Net, CCNet, losses, matching
- [ ] Fusion Code baseline
- [x] Identity-disjoint train / val / test splits for Tongji and 11K Hands (`splits/`)
- [ ] Open-set matching protocol, threshold chosen on the validation split
- [ ] Ablations / cross-dataset experiments, demo video

## 7. Team and task assignment

Full assignment (tasks, owners, reviewers, timeline): [`ASSIGNMENT.md`](ASSIGNMENT.md).
Mandatory workflow rules: [`CONTRIBUTING.md`](CONTRIBUTING.md).

| Member | GitHub | Team | Main responsibility |
|---|---|---|---|
| Nguyễn Việt Hùng (lead) | [@nvhungus](https://github.com/nvhungus) | Shared | Dataset access, identity-disjoint splits, dataset loader, integration |
| Nguyễn Ngọc Khoa | [@khoaoe](https://github.com/khoaoe) | Shared | Matching, evaluation pipeline, bootstrap CI, demo |
| Trần Hoàng Gia Bảo | [@trhgbao](https://github.com/trhgbao) | CO3Net | Original-code run, CO3Net re-implementation |
| Bùi Duy Bảo | [@zeepaulus](https://github.com/zeepaulus) | CO3Net | Losses, training loop, environment, CO3Net experiments |
| Chung Tín Đạt | [@ChungDat](https://github.com/ChungDat) | CCNet | Original-code run, CCNet re-implementation and experiments |
| Tống Thanh Phúc | [@fuxi611](https://github.com/fuxi611) | CCNet | Learnable Gabor layer, Fusion Code baseline, improvement experiment |

The commit history is checked against this table — everyone commits from
their own GitHub account.
