# Code ↔ paper mapping

Input for Section 3 ("Reading the original code") of the Seminar 2 report.
For every row, fill in the **file and function/class** in the official code
(`third_party/…`) and the **section/equation** in the paper. Pin the commit
you read (see `third_party/README.md`).

Legend: ✅ matches the paper · ⚠️ differs from the paper · ❓ not described in the paper

## 1. Component mapping

| # | Component | Paper (CO3Net / CCNet) | CO3Net code | CCNet code | Ours (`src/palmrec/…`) | Status |
|---|---|---|---|---|---|---|
| 1 | Data list / loading, ROI size | Sec. IV-A / Sec. IV-A | `models/dataset.py::TODO`, `data/genText.py` | `models/dataset.py::TODO`, `data/genText.py` | `data/dataset.py` | TODO |
| 2 | Data augmentation | Sec. III-C / TODO | `models/dataset.py::TODO` | `models/dataset.py::TODO` | `data/dataset.py` | ⚠️ see note (e) |
| 3 | Learnable Gabor layer | Eq. (1) / Eq. (1) | `models/compnet.py::TODO` | `models/ccnet.py::TODO` | `models/gabor.py` | ⚠️ see notes (b), (c) |
| 4 | Competition block | TODO / TODO | `models/compnet.py::TODO` | `models/ccnet.py::TODO` | `models/co3net.py`, `models/ccnet.py` | TODO |
| 5 | Coordinate attention (CO3Net) | TODO | `models/compnet.py::TODO` | — | `models/co3net.py` | TODO |
| 6 | SE block (CCNet) | — | — | `models/ccnet.py::TODO` | `models/ccnet.py` | TODO |
| 7 | Feature concat → FC embedding | TODO / TODO | `models/compnet.py::TODO` | `models/ccnet.py::TODO` | models | TODO |
| 8 | Classification loss | Sec. III-C / Sec. III-D | `models/…::TODO` (ArcMargin) | `models/…::TODO` (ArcMargin) | `losses.py` | ⚠️ see note (a) |
| 9 | Supervised contrastive loss | Sec. III-C / Sec. III-D | `loss.py::TODO` | `loss.py::TODO` | `losses.py` | ⚠️ see note (f) |
| 10 | Loss weights 0.8 : 0.2 | Sec. III-C & IV-D / Sec. III-D | `train.py` args `weight1`, `weight2` | `train.py` args `weight1`, `weight2` | `configs/default.yaml` | ⚠️ see note (d) |
| 11 | Training loop, optimizer, LR schedule | Sec. IV-B / Sec. IV-B | `train.py::TODO` | `train.py::TODO` | `scripts/train.py` | TODO |
| 12 | Matching distance `arccos(cos)/π` | TODO / TODO | `inference.py` / `getEER.py::TODO` | `inference.py` / `getEER.py::TODO` | `matching.py` | TODO |
| 13 | EER computation | — | `getEER.py::TODO` | `getEER.py::TODO` | `metrics.py` | TODO |
| 14 | Genuine/impostor distribution | — | `getGI.py::TODO` | `getGI.py::TODO` | `metrics.py::d_prime` | TODO |

## 2. Known paper ↔ code differences (from the Seminar 1 report, Sec. 4)

Verify each one in the pinned code and replace "TODO" with `file:line`.

| Id | Applies to | Paper says | Code does | Where | Impact / our decision |
|---|---|---|---|---|---|
| (a) | both | plain cross-entropy | ArcFace-style margin head, s = 30, m = 0.5 | TODO | TODO |
| (b) | both | θ and ψ of the Gabor kernel are learnable | θ, ψ fixed; only σ, γ, u learned | TODO | TODO |
| (c) | both | not mentioned | Gabor kernel mean is subtracted | TODO | TODO |
| (d) | CO3Net | Sec. III-C: w₁ = 0.2, w₂ = 0.8 | 0.8 : 0.2 (also Sec. IV-D) | TODO | TODO |
| (e) | CO3Net | cropping / rotation hurt palm texture | random resized crop, perspective, rotation ±10° | TODO | TODO |
| (f) | CO3Net | — | contrastive loss on the concatenated, normalised FC outputs (4096 + 2048 = 6144 values); matching uses only the 2048-d output | TODO | TODO |
| (g) | CO3Net | — | model class lives in `models/compnet.py` (file name of the earlier CompNet) | `models/compnet.py` | naming only |

## 3. Undocumented implementation details

List here anything the code does that neither paper mentions (initialisation,
normalisation constants, batch sampler that forces ≥ 1 same-class pair,
LR schedule details, evaluation pairing, …), with `file:line` and why it
was likely chosen.

| Detail | Where | Probable reason |
|---|---|---|
| TODO | TODO | TODO |
