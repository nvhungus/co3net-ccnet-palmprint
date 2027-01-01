# Task Assignment

This file is the **single source of truth** for who does what. The course
compares the commit history with this table, so:

* every task below has exactly **one owner** (the person who commits the
  work) and **one reviewer** (the person who approves and merges the PR):
  the **lead (M1)** for every task; the lead's own tasks are self-reviewed;
* nobody commits work assigned to someone else (see `CONTRIBUTING.md` §3);
* this file can only be changed through a PR approved by the team lead, and
  every change is recorded in the [change log](#7-change-log).

Rules for *how* to work are in [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## 1. Team

| ID | Member | GitHub | Team | Role | Planned contribution |
|---|---|---|---|---|---|
| M1 | Nguyễn Việt Hùng | [@nvhungus](https://github.com/nvhungus) | Shared | **Team lead**, data & protocol, integration | 16.67 % |
| M2 | Nguyễn Ngọc Khoa | [@khoaoe](https://github.com/khoaoe) | Shared | Matching, evaluation, demo | 16.67 % |
| M3 | Trần Hoàng Gia Bảo | [@trhgbao](https://github.com/trhgbao) | CO3Net | CO3Net lead | 16.67 % |
| M4 | Bùi Duy Bảo | [@zeepaulus](https://github.com/zeepaulus) | CO3Net | Losses, training loop, environment | 16.67 % |
| M5 | Chung Tín Đạt | [@ChungDat](https://github.com/ChungDat) | CCNet | CCNet lead | 16.67 % |
| M6 | Tống Thanh Phúc | [@fuxi611](https://github.com/fuxi611) | CCNet | Learnable Gabor layer, Fusion Code baseline | 16.67 % |

**Deputy lead:** M2 (Khoa) — takes over the lead's review and merge duties
if M1 is unavailable for more than 48 h.

## 2. Code ownership and review pairs

The owner writes and maintains the path. **Review rule (since 2026-12-26):**
the lead (M1) approves and merges every PR; the lead's own PRs are merged
after a self-review (`CONTRIBUTING.md` §7). The "Asked for comments" column lists who
the author also requests on GitHub; they reply with Comments and approve only
interface changes (`CONTRIBUTING.md` §5.3). `.github/CODEOWNERS` requests M1
on every PR.

| Path | Owner | Asked for comments |
|---|---|---|
| `data/`, `splits/`, `scripts/prepare_data.py`, `scripts/make_splits.py`, `src/palmrec/data/` | M1 Hùng | M2 Khoa |
| `src/palmrec/matching.py`, `src/palmrec/metrics.py`, `scripts/evaluate.py`, `scripts/demo.py`, `results/` | M2 Khoa | M1 Hùng |
| `src/palmrec/models/co3net.py`, `configs/co3net_*.yaml` | M3 Gia Bảo | M6 Phúc |
| `src/palmrec/losses.py`, `scripts/train.py`, `src/palmrec/utils/`, `configs/default.yaml`, `requirements.txt`, `requirements-lock*.txt`, `pyproject.toml` | M4 Duy Bảo | M5 Đạt |
| `src/palmrec/models/ccnet.py`, `configs/ccnet_*.yaml` | M5 Đạt | M4 Duy Bảo |
| `src/palmrec/models/gabor.py`, `baselines/` | M6 Phúc | M3 Gia Bảo |
| `src/palmrec/models/__init__.py` (model interface) | M4 Duy Bảo | M3 Gia Bảo **and** M5 Đạt |
| `third_party/` (submodule pointers, patches) | M1 Hùng | M3 Gia Bảo / M5 Đạt |
| `docs/code_paper_mapping.md` | rows per §3 | M3 Gia Bảo / M5 Đạt |
| `README.md`, `ASSIGNMENT.md`, `CONTRIBUTING.md`, `.github/` | M1 Hùng | M2 Khoa |
| `report_final/` (integration; chapters per §4) | M1 Hùng | chapter writers |

Tests live next to what they test: whoever owns a module owns its tests in
`tests/`.

## 3. Seminar 2 tasks (experimental-setup stage)

Status values: `todo` · `doing` · `review` · `done`. Every task has a GitHub
Issue with the same ID in its title; the **Issue** column gives its number, which
must appear in the branch name (e.g. S2-05 → `docs/6-mapping-gabor-row`).

| ID | Issue | Task | Owner | Reviewer | Depends on | Deliverable / Definition of Done | Due | Status |
|---|---|---|---|---|---|---|---|---|
| S2-01 | #2 | Obtain datasets: download Tongji (public, no request) and the second dataset 11K Hands (public; IITD access was not granted), record terms of use | M1 | M1 (self-review) | — | Tongji and 11K Hands downloaded and counts checked; access table, terms, file-naming rules and 11K Hands facts filled in `data/README.md` | Week 1 | done |
| S2-02 | #3 | Run the **original CO3Net** code on Tongji (original protocol, reduced epochs allowed) | M3 | M1 | S2-01, S2-13 | `docs/run_reports/original_co3net.md` from the template: environment, command, epochs, EER obtained, errors met; any fix stored as a patch in `third_party/patches/` | Week 2 | done |
| S2-03 | #4 | Run the **original CCNet** code on Tongji (same conditions as S2-02) | M5 | M1 | S2-01, S2-13 | `docs/run_reports/original_ccnet.md`, patches as above | Week 2 | done |
| S2-04 | #5 | Code↔paper mapping, rows 1–2 (data, augmentation) for both papers | M1 | M1 (self-review) | — | Rows filled with `file:function` and paper section; differences explained | Week 1 | done |
| S2-05 | #6 | Mapping row 3 (learnable Gabor) for both papers; verify notes (b), (c) | M6 | M1 | — | Row 3 + notes (b), (c) with `file:line` | Week 1 | done |
| S2-06 | #7 | Mapping rows 4, 5, 7 (CO3Net competition, coordinate attention, FC); notes (e)–(g) | M3 | M1 | — | Rows + notes with `file:line` | Week 1 | done |
| S2-07 | #8 | Mapping rows 4, 6, 7 (CCNet competition block, SE, FC) | M5 | M1 | — | Rows with `file:line` | Week 1 | done |
| S2-08 | #9 | Mapping rows 8–11 (losses, loss weights, training loop) for both papers; notes (a), (d) | M4 | M1 | — | Rows + notes with `file:line` | Week 1 | done |
| S2-09 | #10 | Mapping rows 12–14 (matching, EER, genuine/impostor) for both papers | M2 | M1 | — | Rows with `file:line`; how the official code forms pairs | Week 1 | done |
| S2-10 | #11 | Model **interface contract**: `forward` signature, embedding dimension, config keys | M4 | M1 (interface also approved by M3 + M5) | S2-06, S2-07, S2-08 | Docstring in `src/palmrec/models/__init__.py`; both team leads approve. **No model code is merged before this.** | Week 2 | done |
| S2-11 | #12 | Evaluation protocol: enrolment/probe rule, pair counts, threshold selection on val | M2 | M1 | S2-09 | Section "Protocol" in `splits/README.md`; numbers of genuine/impostor pairs per split | Week 2 | done |
| S2-12 | #13 | Data list generation for Tongji and 11K Hands + identity-disjoint splits | M1 | M1 (self-review) | S2-01 | `prepare_data.py --write-list` writes `data/<dataset>_all.txt`; `splits/tongji/*.txt` and `splits/11khands/*.txt` committed; command logged in `splits/README.md` | Week 2 | done |
| S2-13 | #14 | Environment: final PyTorch/CUDA versions, `requirements-lock.txt`, GPU availability per member | M4 | M1 | — | Lock file committed; README §3 updated | Week 1 | done |
| S2-14 | #15 | Fusion Code baseline design (filters, parameters, matching) | M6 | M1 | — | `baselines/fusion_code/README.md` with parameters taken from the book chapter | Week 2 | done |
| S2-15 | #16 | Demo video script (genuine, impostor, failure case; blurring method) | M2 | M1 | S2-11 | `docs/demo_plan.md` | Week 2 | done |
| S2-16 | #17 | Update README §6 (status) before submission | M1 | M1 (self-review) | all | README reflects the real state at the submission commit | Submission −1 day | done |

### Seminar 2 report (written on Overleaf, not in this repo)

| Report section | Writer(s) | Reviewer |
|---|---|---|
| Cover, method summary (≤ ½ page), response to TA feedback on Seminar 1 | M1 | M2 |
| §2 Setup — data, licenses, identity-disjoint split, threshold on val | M1 | M2 |
| §2 Setup — metrics (M2), baseline (M6), environment, seed, changes vs. papers (M4) | M2, M6, M4 | M5 |
| §3 Code reading — CO3Net part | M3 (model), M4 (losses/training) | M5 |
| §3 Code reading — CCNet part | M5 (model), M6 (Gabor) | M3 |
| §4 Plan — limitations to test, experiments | M4 (CO3Net), M5 (CCNet) | M3 |
| §4 Plan — demo script | M2 | M6 |
| §4 Plan — weekly schedule, risks; Appendix (assignment, AI usage) | M1 | everyone |

## 4. Final-project tasks (after Seminar 2)

Extension tasks that target the bonus criteria of the final project
(section 3.4: experiments on a stated limitation, cross-dataset and
demographic evaluation, an improvement of the original method): **F-14,
F-15, F-19, F-20, owner M1**. They start only after the reproduction tasks
(F-09, F-10) are done; the bonus cannot raise the total above 100 %.

| ID | Issue | Task | Owner | Reviewer | Depends on | Definition of Done | Due | Status |
|---|---|---|---|---|---|---|---|---|
| F-21 | #74 | Kaggle RTX PRO 6000 (Blackwell) environment: PyTorch ≥ 2.7 + CUDA 12.8, `requirements-lock-kaggle.txt` | M4 | M1 | S2-13 | Versions and `get_device_capability() == (12, 0)` recorded in `docs/environment.md`; forward + backward at batch 1024 on the GPU; laptops keep `requirements-lock.txt` | 2027-01-02 | todo |
| F-01 | #75 | `PalmprintDataset` (ROI loading, transforms, two real views per identity) | M1 | M1 (self-review) | S2-12 | Unit test with a fake folder; matches mapping rows 1–2 | 2027-01-03 | review |
| F-02 | #76 | Learnable Gabor layer `gabor.py` | M6 | M1 | S2-10 | Unit test: output shape, zero-mean kernel if adopted, gradients flow | 2027-01-02 | todo |
| F-03 | #77 | CO3Net re-implementation `co3net.py` | M3 | M1 | F-02 | Forward pass test; parameter count compared with the paper | 2027-01-04 | todo |
| F-04 | #78 | CCNet re-implementation `ccnet.py` | M5 | M1 | F-02 | Forward pass test; parameter count compared with the paper | 2027-01-04 | todo |
| F-05 | #79 | Losses: margin head + SupCon `losses.py` | M4 | M1 | S2-10 | Unit tests on toy batches | 2027-01-03 | todo |
| F-06 | #80 | Training loop `train.py` (seed, checkpoints, W&B, score dump) | M4 | M1 | F-01, F-05, F-21 | 1-epoch smoke run on a tiny subset | 2027-01-05 | todo |
| F-07 | #81 | Matching + checkpoint evaluation mode | M2 | M1 | S2-11 | Produces `scores_val.npz`, `scores_test.npz` | 2027-01-03 | todo |
| F-08 | #82 | Fusion Code baseline implementation + scores | M6 | M1 | S2-14, S2-12 | EER on the test split in `results/fusion_code/` | 2027-01-04 | todo |
| F-09 | #83 | Reproduce CO3Net (original protocol) with our code | M3 | M1 | F-03, F-06 | EER vs. paper and vs. S2-02 in `results/` | 2027-01-07 | todo |
| F-10 | #84 | Reproduce CCNet (original protocol) with our code | M5 | M1 | F-04, F-06 | EER vs. paper and vs. S2-03 in `results/` | 2027-01-07 | todo |
| F-11 | #85 | Open-set protocol experiment + `w2` sweep (CO3Net) | M4 | M1 | F-09 | Results table, seeds 0–2 | 2027-01-09 | todo |
| F-12 | #86 | Open-set protocol experiment (CCNet) + ablation of the competition block | M5 | M1 | F-10 | Results table, seeds 0–2 | 2027-01-09 | todo |
| F-13 | #87 | Bootstrap confidence intervals by identity | M2 | M1 | F-07 | CI for every EER in the final tables | 2027-01-06 | todo |
| F-14 | #88 | Cross-dataset test Tongji ↔ 11K Hands (train on one, test on the other, both directions) | M1 | M1 (self-review) | F-09, F-10, F-18 | Results table | 2027-01-08 | todo |
| F-15 | #89 | Improvement from Seminar 1, **Đ2: binary codes** (sign-binarised embeddings matched with the Hamming distance; chosen over Đ3 phase because it needs no new architecture and addresses the template-size / 1:N-cost limitation) | M1 | M1 (self-review) | F-09, F-10 | EER and FNMR@FMR of real-valued vs. binary templates (seeds 0–2, bootstrap CI), template size in bytes; short analysis linked to the limitation it addresses | 2027-01-08 | todo |
| F-16 | #90 | Demo video recording and editing | M2 | M1 | F-07 | Video with blurred biometric regions | 2027-01-11 | todo |
| F-17 | #91 | Final report integration, README final state | M1 | M1 (self-review) | all | Submission package | 2027-01-12 | todo |
| F-18 | #26 | 11K Hands palm ROI extraction (palmar images only) + rewrite of `splits/11khands` to the ROI paths (the list file `data/11khands_all.txt` was done in S2-12) | M1 | M1 (self-review) | S2-01, S2-12 | Script in `scripts/`; ROI 128 × 128 grayscale; failure rate and dropped images reported; blurred sample sheet checked by the reviewer (not committed) | 2026-12-26 | done |
| F-19 | #92 | Demographic analysis on 11K Hands: EER and FNMR@FMR per gender, age group and skin colour (`HandInfo.csv`), with bootstrap CI by identity. Models trained on Tongji (F-14, direction Tongji → 11K) and evaluated on **all 189** 11K Hands subjects, because the 11K test split alone is too small (38 subjects: 10 male, 3 dark skin, 1 over 35) | M1 | M1 (self-review) | F-13, F-14, F-18 | Table per group with number of subjects / genuine / impostor pairs and 95 % CI (subject-level counts on 2026-12-26: 128 female / 61 male; skin 110 medium, 60 fair, 14 dark, 5 very fair); groups too small for a conclusion are flagged; no image in the report | 2027-01-09 | todo |
| F-20 | #93 | 1:N matching cost: identification time and template memory vs. number of enrolled identities (10² … 10⁴, replicated embeddings), real-valued vs. binary templates (F-15) | M1 | M1 (self-review) | F-07, F-15 | Script in `scripts/`, plot + table in `results/`, hardware and library versions noted (CPU) | 2027-01-09 | todo |

### Final-project report (folder `report_final/`, Issue #73)

The final report is written in `report_final/` (same template as the
seminars); `report/` stays as the Seminar 2 version (tag `seminar2`). Every
chapter is its own PR with `Refs #73` on a branch `docs/73-<chapter>`. The
lead merges; the peer reader comments before the merge.

| Chapter (final-project brief) | Writer(s) | Peer reader | Due |
|---|---|---|---|
| 1 Problem and motivation: 1:1 vs 1:N, closed vs open set, one real example of our own (§2.1) | M2 | M6 | 2027-01-05 |
| 2 Prior approaches: ≥ 2 methods, idea, limitation, practical consequence (§2.1) | M6 | M2 | 2027-01-05 |
| 3 Main contributions: theory / technique / experiment, what is new (§2.1) | M3 (CO3Net), M5 (CCNet) | M5 / M3 | 2027-01-05 |
| 5 Experiments of the papers: data, protocol, metrics, reported results (§2.1) | M2 | M1 | 2027-01-05 |
| 6 Link to the book chapter (§2.1) | M6 | M1 | 2027-01-05 |
| 4 Method: notation and formal problem, **our own enrolment + recognition diagram**, every component and why, theory, time / memory / template size / 1:N cost (§2.1) | M3, M5 (models), M4 (losses), M1 (diagram, complexity) | M2 | 2027-01-09 |
| 7 Assessment: ≥ 2 strengths with evidence, ≥ 2 testable limitations, ≥ 1 improvement, our view (§2.2) | M1, M4 | M5 | 2027-01-09 |
| 8 Reproduction setup (§3.1) | M1, M4 | M2 | 2027-01-09 |
| 9 Code analysis: code vs formulas, omitted details, design reasons, effect of removing a part (§3.2) | M3, M5 | M6 | 2027-01-09 |
| 10 Results vs the papers: relative difference, ROC/DET, CMC / Rank-1, ISO/IEC 19795-1 terms, FTE, explanations (§3.3) | M2 + owner of each experiment | M1 | 2027-01-10 |
| 11 Bonus: ablation, `w2` sweep, cross-dataset, demographics, binary codes, 1:N cost (§3.4) | M1, M4, M5 | M3 | 2027-01-10 |
| Appendix: assignment with completion rate and signatures of all six members, AI declaration, response to feedback (§5) | M1 | everyone | 2027-01-12 |

## 5. Timeline

Deadlines: Seminar 2 on **2026-12-31**, final project on **2027-01-15**
(final-project brief). Target: everything done and submitted by **2027-01-12**.
Long training runs use the Kaggle RTX PRO 6000 (96 GB, full batch 1024) and
start as soon as F-06 works.

| Phase | Dates | Milestone |
|---|---|---|
| 0 | 2026-12-16 → 2026-12-31 | S2-01 … S2-16 done; **Seminar 2 submission** (tag `seminar2`) |
| 1 | 2027-01-01 → 2027-01-03 | F-21, F-02 by 01-02 (they block F-06, F-03, F-04); F-01, F-05, F-07 by 01-03 |
| 2 | 2027-01-04 → 2027-01-05 | F-03, F-04, F-08 by 01-04; F-06 (1-epoch smoke run) by 01-05; first training run starts the evening of 01-05 |
| 3 | 2027-01-06 → 2027-01-09 | F-13 by 01-06; F-09, F-10 (3 seeds) by 01-07; F-14, F-15 by 01-08; F-11, F-12, F-19, F-20 by 01-09 |
| 4 | 2027-01-10 → 2027-01-12 | 01-10 final commit frozen; F-16 video by 01-11; F-17, everyone signs the assignment table, **final submission** 01-12 (tag `final`) |

Progress check: every member posts one line in the group chat around 21:00
each day (done / blocked). A task more than one day late is helped or
reassigned by the lead.

## 6. Contribution tracking

* Contribution is measured by **finished tasks** (merged PRs closing the
  task's Issue), not by line counts.
* At each submission the lead fills the table below from the merged PRs;
  every member must approve it in the submission PR.
* Re-assigning a task (illness, blocked GPU, …) is allowed only through a PR
  to this file, approved by the lead and the two members involved, with a
  line in the change log.

| Member | Tasks done (Seminar 2) | Tasks done (final) | Agreed % |
|---|---|---|---|
| M1 Hùng | | | |
| M2 Khoa | | | |
| M3 Gia Bảo | | | |
| M4 Duy Bảo | | | |
| M5 Đạt | | | |
| M6 Phúc | | | |

## 7. Change log

| Date | Change | Approved by |
|---|---|---|
| 2026-12-16 | Initial assignment | M1 (pending team sign-off) |
| 2026-12-26 | Review rule: the lead (M1) reviews and merges every PR; the lead's own PRs are self-reviewed. Former review pairs become "asked for comments" (§2); task reviewers in §3–§4 updated | M1 |
| 2026-12-26 | Extension tasks: added F-19 (demographic analysis on 11K Hands) and F-20 (1:N matching cost); F-15 fixed to Đ2 (binary codes) and moved from M6 to M1; all extension tasks (F-14, F-15, F-19, F-20) owned by M1 | M1 |
| 2027-01-01 | Final project: Issue numbers, due dates and status added to §4; new task F-21 (Kaggle Blackwell environment, M4; F-06 now depends on it); final-report chapter allocation added (Issue #73) | M1 |
| 2027-01-01 | Due dates staggered by dependency: F-21, F-02 → 01-02; F-03, F-04, F-08 → 01-04; F-13 → 01-06; F-09, F-10 → 01-07; F-14, F-15 → 01-08; timeline §5 and daily progress check updated | M1 Hùng |

## 8. Sign-off (Issue #18)

Each member confirms they have read this file and `CONTRIBUTING.md` by
adding the date to their own row **in their own PR** (branch
`docs/<issue>-signoff-<github-name>`). This is also everyone's first
practice of the branch → PR → review → merge workflow.

| Member | Read and agreed on |
|---|---|
| M1 Hùng | 2026-12-26 |
| M2 Khoa | 2026-12-26 |
| M3 Gia Bảo | 2026-12-29 |
| M4 Duy Bảo | 2026-12-24 |
| M5 Đạt | 2026-12-26 |
| M6 Phúc | 2026-12-23 |
