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
| 3 | Learnable Gabor layer | Eq. (1) / Eq. (1) | `models/compnet.py::GaborConv2d` (L10–95: params L40–52, `genGaborBank` L55–86, `forward` L89–95); built in `CompetitiveBlock.__init__` L176–177 | `models/ccnet.py::GaborConv2d` (L9–94: params L39–51, `genGaborBank` L54–85, `forward` L88–94); built in `CompetitiveBlock_Mul_Ord_Comp.__init__` L141–144 | `models/gabor.py` | ⚠️ see notes (b), (c), (h), (i) |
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

### Row 3 in detail — learnable Gabor layer per branch (S2-05)

Formula in the code (both repos, `GaborConv2d.genGaborBank`; CO3Net
`compnet.py` L55–86, CCNet `ccnet.py` L54–85), for output channel k = 0…N−1:

```
x_θ =  x cos θ_k + y sin θ_k          y_θ = −x sin θ_k + y cos θ_k
G_k(x, y) = −exp( −((γ x_θ)² + y_θ²) / (16 σ²) ) · cos(2π f x_θ + ψ)
G_k ← G_k − mean(G_k)                  # zero-DC, note (c)
```

It maps to Eq. (1) of both papers (real Gabor: Gaussian envelope × cosine
carrier, rotated by θ, aspect ratio γ, frequency f = u, phase ψ). Checked in
both PDFs (2026-12-26; CO3Net p. 4, CCNet p. 5162): the first two lines are
**exactly** Eq. (1), including the minus sign, γ on x′ and 2(2√2σ)² = 16σ².
Only the mean subtraction (third line) is not in the papers.

Per branch, measured on a 128 × 128 input (forward pass of the pinned code,
2026-12-21). Orientations θ_k = kπ/N, ψ = 0 (fixed); σ, f, γ = initial values
of the three learnable scalars.

| Branch | Kernel | N (orient.) | σ / f / γ init | CO3Net: Gabor 1 → Gabor 2 (stride, pad → map) | CCNet: Gabor 1 → Gabor 2 (stride, pad → map) |
|---|---|---|---|---|---|
| CB1 (`init_ratio` 1) | 35 × 35 | 9 | 9.2 / 0.057 / 2.0 | s3, p17 → 43×43 · s1, p17 → 43×43 | s2, p17 → 64×64 · s2, p17 → 32×32 |
| CB2 (`init_ratio` 0.5) | 17 × 17 | 36 | 4.6 / 0.114 / 2.0 | s3, p8 → 43×43 · s1, p8 → 43×43 | s2, p8 → 64×64 · s2, p8 → 32×32 |
| CB3 (`init_ratio` 0.25) | 7 × 7 | 9 | 2.3 / 0.228 / 2.0 | s3, p3 → 43×43 · s1, p3 → 43×43 | s2, p3 → 64×64 · s2, p3 → 32×32 |

Where: CO3Net `compnet.py` L274–276 (branches), L176–177 (strides); CCNet
`ccnet.py` L259–261 (branches), L141–144 (strides). Kernel sizes 35/17/7 and
orientations 9/36/9 from the Seminar 1 report are **confirmed**. Gabor 2 has
`channel_in = N` in every branch (note (i)).

**CO3Net vs CCNet.** The `GaborConv2d` class is byte-for-byte identical in
both repositories (same formula, initial values, fixed θ/ψ, zero-DC). The two
networks differ only in how they use it:

| | CO3Net | CCNet |
|---|---|---|
| Strides of Gabor 1 / Gabor 2 | 3 / 1 (argument used) | 2 / 2 (hard-coded, argument ignored — note (h)) |
| Input of Gabor 2 | coordinate-attention output of Gabor 1 (L195–196) | raw Gabor 1 response (L167 → L179) |
| Features kept | only the 2nd-order response goes to the competition | both 1st- and 2nd-order responses go to separate competition + SE + conv paths and are concatenated (L169–188) |

## 2. Known paper ↔ code differences (from the Seminar 1 report, Sec. 4)

Verify each one in the pinned code and replace "TODO" with `file:line`.

| Id | Applies to | Paper says | Code does | Where | Impact / our decision |
|---|---|---|---|---|---|
| (a) | both | plain cross-entropy | ArcFace-style margin head, s = 30, m = 0.5 | TODO | TODO |
| (b) | both | CO3Net (p. 4) lists ψ, γ, σ, u and θ as the parameters learned by the LGFs; CCNet (p. 5162) only says that the filters "optimize the hyperparameters" | **Confirmed.** θ and ψ are `nn.Parameter(..., requires_grad=False)`: θ_k = kπ/N (k = 0…N−1, N = channels), ψ = 0. Only three **scalars per Gabor layer** are learned — σ (init 9.2·r), γ (init 2.0), f = u (init 0.057/r), r = `init_ratio` ∈ {1, 0.5, 0.25} for CB1/CB2/CB3 — shared by all N orientations. Checked numerically (PyTorch 2.x CPU, 2026-12-21): after `backward()`, `theta.grad` and `psi.grad` are `None`; σ, γ, f get non-zero gradients | CO3Net `models/compnet.py` L40–42 (init), L46–47 (γ, σ), **L48 (θ fixed)**, L51 (f), **L52 (ψ fixed)**; CCNet `models/ccnet.py` L39–41, L45–46, **L47**, L50, **L51**. Both are passed to `optim.Adam(net.parameters())` (CO3Net `train.py` L372, CCNet `train.py` L374) but never change | Fixed, evenly spaced θ keeps the "competition over orientations" meaning: channel k always means orientation kπ/N, so the soft-argmax over channels stays an orientation code (as in CompCode). Learnable θ could make two channels drift to the same angle. **Proposed decision (confirm in F-02):** `gabor.py` reproduces the code (θ, ψ fixed; σ, γ, f learnable, one scalar each per layer), exposes `learn_theta` / `learn_psi` flags defaulting to `False`, and the report states the paper ↔ code gap. Optional ablation (F-12/F-15): `learn_theta=True` |
| (c) | both | not mentioned | **Confirmed.** After building the bank, the mean over the kernel window is subtracted from every filter: `gb = gb - gb.mean(dim=[2,3], keepdim=True)`. Numerically, max \|mean\| over filters = 1.1e-8 (float32 round-off) | CO3Net `models/compnet.py` **L84**; CCNet `models/ccnet.py` **L83** | Zero-DC filter: the response does not depend on the local mean brightness of the ROI, only on texture — exactly the adjustment of PalmCode / Fusion Code ([PC] Eq. 2, see `baselines/fusion_code/README.md` §2). Important for contactless Tongji images with uneven illumination. **Proposed decision (confirm in F-02):** keep it (`zero_mean=True` default in `gabor.py`), unit test checks \|mean\| < 1e-6 |
| (d) | CO3Net | Sec. III-C: w₁ = 0.2, w₂ = 0.8 | 0.8 : 0.2 (also Sec. IV-D) | TODO | TODO |
| (e) | CO3Net | cropping / rotation hurt palm texture | random resized crop, perspective, rotation ±10° | TODO | TODO |
| (f) | CO3Net | — | contrastive loss on the concatenated, normalised FC outputs (4096 + 2048 = 6144 values); matching uses only the 2048-d output | TODO | TODO |
| (g) | CO3Net | — | model class lives in `models/compnet.py` (file name of the earlier CompNet) | `models/compnet.py` | naming only |
| (h) | CCNet | Fig. 1 (p. 5163) gives stride 2 for both Gabor layers of every branch (k35n9s2, k17n36s2, k7n9s2), **the same as the code computes**; only the `stride=3` argument in the code is misleading | the `stride` (and `padding`) argument of `CompetitiveBlock_Mul_Ord_Comp` is **ignored**: both Gabor layers are built with a hard-coded `stride=2`, padding `ksize//2`. A 128×128 ROI gives 64×64 (1st order) and 32×32 (2nd order) maps. CO3Net uses the argument: stride 3 then 1 → 43×43 and 43×43 (checked by a forward pass) | CCNet `models/ccnet.py` L141–144 (stride=2), L259–261 (stride=3 passed, unused); CO3Net `models/compnet.py` L176–177 | Must be copied **as the code does it** to get the FC input size 13,152 (`ccnet.py` L263); with stride 3 the concatenated feature would be 5,232 (checked), so `fc` would fail. `gabor.py` takes `stride`/`padding` explicitly; `ccnet.py` (M5) passes 2 |
| (i) | both | CCNet: "2nd-order" texture = Gabor applied to the 1st-order response | the 2nd Gabor layer has `channel_in = N`, but its kernel is **the same 2-D Gabor for every input channel** (coordinates repeated over `channel_in`, θ only per output channel). So it equals one Gabor bank applied to the **sum over channels** of the 1st-order response (verified: kernel slices identical across the 9 input channels). CCNet feeds the raw 1st-order response (not the softmax output) into it; CO3Net feeds the coordinate-attention output | CCNet `models/ccnet.py` L65–66 (repeat over `channel_in`), L143–144, L167 → L179; CO3Net `models/compnet.py` L66–67, L177, L193–196 | Cheaper than a full N×N bank (still 3 learnable scalars). Consequence: the 2nd order cannot weight orientations of the 1st order separately. `gabor.py` must reproduce it (kernel `[N_out, N_in, k, k]` built by repeating one `[N_out, 1, k, k]` bank) |

## 3. Undocumented implementation details

List here anything the code does that neither paper mentions (initialisation,
normalisation constants, batch sampler that forces ≥ 1 same-class pair,
LR schedule details, evaluation pairing, …), with `file:line` and why it
was likely chosen.

| Detail | Where | Probable reason |
|---|---|---|
| **Gabor formula differs from the textbook form, but matches Eq. (1) of both papers** (checked in the PDFs, 2026-12-26): code computes `-exp(-0.5·((γ·x_θ)² + y_θ²) / (8σ²)) · cos(2π f x_θ + ψ)`. So (1) γ multiplies **x_θ** (the direction of the wave), not y_θ; (2) the variance term is 8σ² (envelope std = √8·σ ≈ 2.83σ along y_θ, 2.83σ/γ along x_θ); (3) there is a leading **minus** sign; (4) only the real (cosine) part is used | CO3Net `compnet.py` L77–82; CCNet `ccnet.py` L76–81 | (3): with ψ = 0 the kernel centre is negative, so a **dark** palm line on brighter skin gives a **positive** response, and the softmax competition (max over orientations) picks the orientation of the darkest line, as in CompCode. (1)–(2) are re-parameterisations, probably inherited from the same authors' earlier CompNet code; they do not change what the layer can represent, but the learned σ, γ cannot be compared directly with values from other papers |
| **Initial values** σ = 9.2·r, f = 0.057/r, γ = 2, with r = 1, 0.5, 0.25 for CB1/CB2/CB3 (kernel 35/17/7) | CO3Net `compnet.py` L40–42, L274–276; CCNet `ccnet.py` L39–41, L259–261 | Multi-scale bank: each smaller branch halves the scale (wavelength 1/f = 17.5, 8.8, 4.4 px) and its kernel. Each kernel spans about 2 wavelengths (35/17.5, 17/8.8, 7/4.4) |
| **Envelope is truncated by the kernel window**: along y_θ the envelope std (2.83σ = 26 / 13 / 6.5 px) is larger than the half-window (17 / 8 / 3 px) in all three branches at initialisation | follows from L40–42 + kernel sizes | Not documented. The filter acts almost like a windowed cosine across the line direction; σ can still learn to shrink. Relevant when interpreting learned σ (report §3) |
| One σ, γ, f **shared by all orientations** of a layer (scalars); θ_k = kπ/N | CO3Net `compnet.py` L46–52; CCNet `ccnet.py` L45–51 | Keeps the N filters identical up to rotation, so the competition compares orientations only, not different filter shapes; only 3 Gabor parameters per layer (18 in each network) |
| The kernel is **rebuilt at every forward pass** from (σ, γ, f, θ, ψ) and stored in `self.kernel` | CO3Net `compnet.py` L89–95; CCNet `ccnet.py` L88–94 | Required so gradients flow to σ, γ, f; cost is negligible next to the conv. `self.kernel` keeps the last kernel for visualisation |
| TODO (other members: data, competition, losses, training, matching) | TODO | TODO |
