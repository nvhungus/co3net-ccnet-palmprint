# Code ↔ paper mapping

Input for Section 3 ("Reading the original code") of the Seminar 2 report.
For every row, fill in the **file and function/class** in the official code
(`third_party/…`) and the **section/equation** in the paper. Pin the commit
you read (see `third_party/README.md`).

Legend: ✅ matches the paper · ⚠️ differs from the paper · ❓ not described in the paper

## 1. Component mapping

| # | Component | Paper (CO3Net / CCNet) | CO3Net code | CCNet code | Ours (`src/palmrec/…`) | Status |
|---|---|---|---|---|---|---|
| 1 | Data list / loading, ROI size | Sec. IV-A, IV-B / Sec. IV-A (Tongji: 600 palms, session 1 = train, session 2 = test; 60,000 genuine / 35,940,000 impostor matchings). ROI size and normalisation: **not stated** in either paper | `models/dataset.py::MyDataset._read_txt_file` (L109–120: `<path> <label>` per line, label = palm index 0…599), `MyDataset.__getitem__` L142, L145 (`Image.open(...).convert('L')`), `__init__` L78–85 (test: `Resize(128)` → `ToTensor` → `NormSingleROI`), `NormSingleROI` L11–47 (z-score over pixels > 0 only, L33–40); lists `data/train_Tongji.txt`, `data/test_Tongji.txt` (6,000 lines each); loaders `train.py` L355–359; `data/genText.py` L16–18 (label = (N−1)//10) | identical to CO3Net (`models/dataset.py` byte-for-byte the same; same two list files); loaders `train.py` L357–361 | `data/dataset.py`, `data/catalog.py`, `splits/` | ✅ protocol (session 1 → train / gallery, session 2 → test / probe, label = palm) · ❓ ROI 128 × 128, grayscale, per-image z-score: code only, see §3 |
| 2 | Data augmentation; two "real-sample" views | Sec. I and III-C (cropping, cutout, flipping, rotating "destroy" texture / orientation; pairs from real samples, "at least one intraclass [sample] in each batch") / **not described** (Sec. III-D only defines the positives P(i)) | `models/dataset.py::MyDataset.__init__` L87–102 (train): `Resize(128)` → `RandomChoice` of **one** of {contrast jitter 0.05 (L91), `RandomResizedCrop` scale 0.8–1 (L92), `RandomPerspective` 0.15, p = 1 (L93), `RandomRotation` ±10° about the top-centre or left-centre point (L94–97)} → `ToTensor` → `NormSingleROI`; test: no augmentation (L78–85). Second view: `__getitem__` L131–140 draws **another image of the same label** (never the same index) when `train=True`, the same image when `train=False`; both views are augmented independently (L142–146). Used in `train.py` L253–272: CE on view 1 only (L271), contrastive loss on both views (L264, L272) | identical to CO3Net (same file and lines; `train.py` L253–272 identical) | `data/dataset.py` | ⚠️ CO3Net: the code uses cropping and rotation that Sec. III-C calls harmful — note (e) · ❓ CCNet: augmentation not described · ✅ real-sample pairs (implemented as one same-palm partner per sample, which guarantees ≥ 1 positive per batch) |
| 3 | Learnable Gabor layer | Eq. (1) / Eq. (1) | `models/compnet.py::GaborConv2d` (L10–95: params L40–52, `genGaborBank` L55–86, `forward` L89–95); built in `CompetitiveBlock.__init__` L176–177 | `models/ccnet.py::GaborConv2d` (L9–94: params L39–51, `genGaborBank` L54–85, `forward` L88–94); built in `CompetitiveBlock_Mul_Ord_Comp.__init__` L141–144 | `models/gabor.py::LearnableGabor` (`kernel_bank`, `forward`) | ⚠️ see notes (b), (c), (h), (i) |
| 4 | Competition block | CO3Net: Sec. III-B, Eq. (8), Fig. 1 <br> CCNet: Sec. III-C, Eq. (2), Eq. (3) | `models/compnet.py::CompetitiveBlock` (L150–208): α, β L183–184, softmax over channels L185, L199–201; conv–pool–conv after it L188–190, L204–206; three branches `co3net.__init__` L274–276 | `models/ccnet.py::CompetitiveBlock_Mul_Ord_Comp` (L114–190: `forward` L164–190); built in `ccnet.__init__` L259–261 | `models/co3net.py`, `models/ccnet.py` | CO3Net: ✅ Eq. (8) and Fig. 1, but β has no effect, note (k).<br>✅ CCNet: `weight_chan` (paper's `w_c`) defaults to `0.8`, `weight_spa` = (1 - 0.8) / 2 = 0.1 (`models/ccnet.py` L161-162) |
| 5 | Coordinate attention (CO3Net) | Sec. III-B, Eqs. (2)–(7), Fig. 1 | `models/compnet.py::CoordAtt` (L113–148), `h_swish` / `h_sigmoid` (L97–111); used twice per branch: built L179–180, applied L195 and L197 | — | `models/co3net.py` | ⚠️ activation differs from Eq. (4), note (l); the rest matches |
| 6 | SE block (CCNet) | Sec. III-C (after Eq. (3)) | — | `models/ccnet.py::SELayer` (L96-111: `forward` L107-111); built in `CompetitiveBlock_Mul_Ord_Comp.__init__` L158-159 | `models/ccnet.py` | ❓ paper describes SELayer but does not explain the architecture of this layer. Even though it is a "Squeeze-and-Excitation" layer, the reduction ratio used in CCNet is set to 1 |
| 7 | Feature concat → FC embedding | CO3: Sec. III-A (three branches concatenated), Fig. 1 (two FC layers); **sizes not stated** <br> CCNet: Fig. 1, Sec. III-D (loss heads) | `models/compnet.py::co3net`: layers L278–280, `forward` L289–302, `getFeatureCode` L304–318 | `models/ccnet.py::ccnet`: layers L263–267, `forward` L269–282, `getFeatureCode` L284–298 | models | CO3Net: ❓ FC sizes, dropout and the feature used by the contrastive loss are not in the paper, note (f). <br> ⚠️ CCNet: concat (`13,152`) → `fc` (`4,096`) → `fc1` (`2,048`); `forward()` returns `ArcMargin(dropout(fc1))` and L2-normalized `fe=cat(fc, fc1)` (`6,144`-d, `SupConLoss`), while `getFeatureCode()` returns L2-normalized `fc1` (`2,048`-d, matching), see "Row 7 in detail" and notes (a), (f) |
| 8 | Classification loss | Sec. III-C / Sec. III-D | `models/compnet.py::ArcMarginProduct` (L210–261; `self.arclayer` L282, L300) + `train.py` `nn.CrossEntropyLoss` (L369, `fit` L271) | `models/ccnet.py::ArcMarginProduct` (L193–244; `self.arclayer_` L267, L280) + `train.py` `nn.CrossEntropyLoss` (L371, `fit` L271) | `losses.py` | ⚠️ see note (a) |
| 9 | Supervised contrastive loss | Sec. III-C / Sec. III-D | `loss.py::SupConLoss` (L11–98, `contrast_mode='all'`, `temp=0.07`, L370); `train.py::fit` L264, L272 on `[B, 2, 6144]` | `loss.py::SupConLoss` (L11–98, identical, L372); `train.py::fit` L264, L272 on `[B, 2, 6144]` | `losses.py` | ⚠️ see note (f) |
| 10 | Loss weights 0.8 : 0.2 | Sec. III-C & IV-D / Sec. III-D | `train.py` args `--weight1` (`0.8`, L307), `--weight2` (`0.2`, L308); `fit` L274 (`weight1*ce + weight2*ce2`) | `train.py` args `--weight1` (`0.8`, L307), `--weight2` (`0.2`, L308); `fit` L274 (`weight1*ce + weight2*ce2`) | `configs/default.yaml` | ⚠️ see note (d) |
| 11 | Training loop, optimizer, LR schedule | Sec. IV-B / Sec. IV-A (CCNet paper: `lr=0.01`, `batch=512`) | `train.py::fit` (L237–296) & `__main__` (L298–420): `Adam(lr=1e-3)` L372, `StepLR(500, γ=0.8)` L373, `bs=1024` L304, `3000` ep L305, `MyDataset.__getitem__` L133–139 | `train.py::fit` (L237–296) & `__main__` (L298–422): `Adam(lr=1e-3)` L374, `StepLR(500, γ=0.8)` L375, `bs=1024` L304, `3000` ep L305, `MyDataset.__getitem__` L133–139 | `scripts/train.py` | ⚠️ see note (m) & §3 |
| 12 | Matching distance `arccos(cos)/π` | Sec. III-C, Eq. (12) / not given, note (j) | `train.py::test` L140–141 (also L214–215); embedding: `models/compnet.py::co3net.getFeatureCode` L304–318 | `train.py::test` L140–141 (also L214–215), `inference.py::test` L219–220; embedding: `models/ccnet.py::ccnet.getFeatureCode` L284–298 | `matching.py` | ✅ CO3Net: same formula. ❓ CCNet: same code, but the paper gives no matching formula. See "Rows 12–14 in detail" |
| 13 | EER computation | Sec. IV-C (definition only) / Sec. IV-B (definition only) | `getEER.py` (script, no functions): L82–83, L98–102, L109–113; second estimate L124–128 | `getEER.py`, identical file | `metrics.py::eer` | ❓ both papers define EER but not how it is interpolated; the code and `metrics.eer` give the same EER (checked) |
| 14 | Genuine/impostor pairs and their distribution | Sec. IV-A (pairs, counts), Fig. 5 (distributions) / Sec. IV-A (pairs, counts), Fig. 4 and Table III (distributions) | pairs: `train.py::test` L134–148 and L207–222; distribution: `getGI.py` (script) L73–80, L100–135, L149–162 | pairs: `train.py::test`, same lines, and `inference.py::test` L213–227; `getGI.py`, identical file | `matching.py::genuine_impostor_scores`, `metrics.py::d_prime` | ✅ the pair counts of both papers are those of L134–148 (CCNet prints the two IITD counts swapped, note (j)) |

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

### Rows 4, 5, 7 in detail — CO3Net model (S2-06)

All line numbers are in CO3Net `models/compnet.py`. Shapes were measured with
a forward pass of the pinned code on a 128 × 128 input (2026-12-26).

One branch (`CompetitiveBlock.forward`, L192–208), in the order of Fig. 1:

| Step | Code | CB1 (k = 35) | CB2 (k = 17) | CB3 (k = 7) |
|---|---|---|---|---|
| Gabor 1, stride 3 | L193 | 9 × 43 × 43 | 36 × 43 × 43 | 9 × 43 × 43 |
| Coordinate attention 1 | L195 | same | same | same |
| Gabor 2, stride 1 | L196 | same | same | same |
| Coordinate attention 2 | L197 | same | same | same |
| α(x − β), softmax over channels | L199–201 | same | same | same |
| Conv 5 × 5, no padding | L204 | 32 × 39 × 39 | 32 × 39 × 39 | 32 × 39 × 39 |
| Max pooling 2 × 2 | L205 | 32 × 19 × 19 | 32 × 19 × 19 | 32 × 19 × 19 |
| Conv 1 × 1 | L206 | 12 × 19 × 19 | 24 × 19 × 19 | 12 × 19 × 19 |
| Flattened | L289–291 | 4,332 | 8,664 | 4,332 |

Kernel sizes, channel counts and strides are the ones printed in Fig. 1 (p. 4).

**Row 4, competition.** The competition is applied **once per branch, after the
second Gabor layer** and its attention block (L196–201), as in Fig. 1 and the
Seminar 1 report; the first-order responses do not enter it (CCNet differs, see
row 3). Channel k is orientation θ_k = kπ/N (row 3), so the
softmax over channels (`dim=1`) compares the orientations at each position. It
replaces the hard argmax of CompCode: the output keeps a weight for every
orientation and is differentiable. α and β are one learnable scalar each per
branch (init 1 and 0). The code gives the same values as Eq. (8) written out
literally (difference < 1e-6 on four Tongji ROIs).

**Row 5, coordinate attention.** Average pooling along each image axis
(L132–133, Eqs. (2)–(3)) → concatenation, shared 1 × 1 convolution, batch
normalisation, activation (L135–138, Eq. (4)) → split, one 1 × 1 convolution
and sigmoid per axis (L140–144, Eqs. (5)–(6)) → the input is multiplied by
both weights (L146, Eq. (7)). Compared with the original block (Hou et al.,
CVPR 2021, arXiv:2103.02907, Sec. 3.2, Eqs. (4)–(9), and their released
`coordatt.py`):

* the code is the same as theirs apart from one default value: `reduction=1`
  instead of 32 (L114). With 9, 36 and 9 channels, `mip = max(8, C / r)` (L119)
  would be 8 in all branches for r = 32; here it stays 9, 36, 9, so the channels
  are not compressed. The CO3Net paper does not mention this;
* Hou et al. only call δ "a non-linear activation function"; their code uses
  h-swish, and so does CO3Net, although the CO3Net paper says ReLU (note (l)).

**Row 7, embedding.** Concatenation 4,332 + 8,664 + 4,332 = 17,328 (L292) →
FC 4,096 (L296) → FC 2,048 (L297). Three outputs use these layers:

| Output | Built from | Where | Used by |
|---|---|---|---|
| logits | 2,048 values → dropout 0.5 → margin head | L299–300 | cross-entropy (rows 8, 10) |
| contrastive feature | both FC outputs concatenated (6,144), then L2-normalised once | L298, L302 | SupCon (row 9), note (f) |
| matching feature | 2,048 values, L2-normalised, no dropout | `getFeatureCode` L314–316 | matching (row 12) |

Feature sizes agree with the Seminar 1 report (17,328 → 4,096 → 2,048).
Parameter count, `sum(p.numel() for p in model.parameters())`:

| Part | Parameters |
|---|---|
| Three branches | 54,306 (114 of them fixed: θ and ψ, note (b)) |
| FC 17,328 → 4,096 | 70,979,584 |
| FC 4,096 → 2,048 | 8,390,656 |
| **Network without the classifier** | **79,424,546** |
| Margin head, 2,048 × 600 (Tongji) | 1,228,800 |
| **Total for Tongji** | **80,653,346** |

The "~79.4 M" of the Seminar 1 report is the count **without** the classifier,
which is not used for matching. The first FC layer alone holds 88 % of the total.
The paper gives no parameter count, so F-03 is compared with this table.

### Row 7 in detail — CCNet feature concat, FC embedding, and heads

In `third_party/CCNet/models/ccnet.py` (`ccnet.__init__` L263–267, `forward`
L269–282, `getFeatureCode` L284–298), for input `(B, 1, 128, 128)`:

| Stage | Code (`ccnet.py`) | Output shape | Used in |
|---|---|---|---|
| Branch concat | `torch.cat((x1, x2, x3), dim=1)` (L274) | `(B, 13152)` (`13152=3×4384`) | `forward`, `getFeatureCode` |
| `fc` | `Linear(13152, 4096)` (L263, L276) | `(B, 4096)` | `forward`, `getFeatureCode` |
| `fc1` | `Linear(4096, 2048)` (L264, L277) | `(B, 2048)` | `forward`, `getFeatureCode` |
| `fe` | `F.normalize(cat(fc, fc1), dim=-1)` (L278, L282) | `(B, 6144)` (`6144=4096+2048`) | `forward` → `SupConLoss` |
| `drop` | `Dropout(p=0.5)` on `fc1` (L265, L279) | `(B, 2048)` | `forward` only |
| `arclayer_` | `ArcMarginProduct(2048, num_classes, s=30, m=0.5)` (L267, L280) | `(B, num_classes)` | `forward` → CE loss |
| `getFeatureCode` | `fc1 / \|\|fc1\|\|_2` (L284–298) | `(B, 2048)` | `train.py::test`, `inference.py` |

Paper ↔ code gaps and design notes:

- `Dropout(p=0.5)` is applied only to `fc1` before `arclayer_`, not to `fe`.
- **`forward()` vs. `getFeatureCode()`**: `forward()` returns `(logits, F.normalize(fe))` where `fe` (`6,144`-d) is used exclusively for `SupConLoss` (note f). Matching (`arccos(cos)/π`, Row 12) calls `getFeatureCode()`, which bypasses `fe`, `drop`, and `arclayer_` and returns the L2-normalized `2,048`-d `fc1` embedding.
- **ArcMargin head**: `ArcMarginProduct(s=30, m=0.5)` replaces a plain linear classifier + cross-entropy (note a).
- **Parameter count (Tongji, `num_classes=600`)**: `63,543,290` (`~63.5M`) total trainable (`fc` `53,874,688` + `fc1` `8,390,656` + `arclayer_` `1,228,800` + CBs `49,146` excludes the fixed θ and ψ), or `~62.3M` without `arclayer_`.

### Rows 8–11 in detail — losses, training loop, sampler & seed (S2-08)

Checked on the pinned commits (`CO3Net` `7ba64943`, `CCNet` `9f1d83df`, 2026-12-26).

* **Classification head (`ArcMarginProduct`):** Identical class in both repos (`CO3Net/models/compnet.py` L210–261, `CCNet/models/ccnet.py` L193–244), adapted from `ronghuaiyang/arcface-pytorch`, with `in_features=2048`, `out_features=num_classes`, `s=30.0`, `m=0.50`, `easy_margin=False`, Xavier-uniform weight init. Applied after `Dropout(p=0.5)` (`compnet.py` L299–300, `ccnet.py` L279–280). During `self.training`, applies `cos(θ + m)` to the target class and scales all logits by `s`; in eval mode, returns `s * cosine` without margin. Fed into `nn.CrossEntropyLoss()` (CO3Net `train.py` L369, CCNet `train.py` L371; applied in `fit` L271).
* **Supervised contrastive loss (`SupConLoss`):** Byte-for-byte identical in both repos (`loss.py` L11–98, Yonglong Tian's reference implementation), instantiated with `temperature=args.temp` (`0.07`), `base_temperature=args.temp` (`0.07`), `contrast_mode='all'` (CO3Net `train.py` L370, CCNet `train.py` L372). Both models build `fe = F.normalize(torch.cat((x1, x), dim=1), dim=-1)` of dimension `4096 + 2048 = 6144` (`compnet.py` L297–302, `ccnet.py` L277–282); `fit()` stacks the two views as `[B, 2, 6144]` (`train.py` L264, L272).
* **Optimizer, LR schedule & training hyper-parameters:** `optim.Adam(net.parameters(), lr=0.001)` with `lr_scheduler.StepLR(optimizer, step_size=redstep, gamma=0.8)` (`redstep=500`), `batch_size=1024`, `epoch_num=3000`, `weight1=0.8`, `weight2=0.2`, `temp=0.07` (CO3Net `train.py` L304–316, L372–373; CCNet `train.py` L304–317, L374–375). `scheduler.step()` runs once per epoch after `fit()`. Note: CCNet Sec. IV-A reports `lr = 0.01` and `batch_size = 512`, whereas the code defaults to `0.001` and `1024` (note (m)).
* **Same-class pairing & seed handling:** There is **no custom `BatchSampler`**. Instead, `DataLoader(..., shuffle=True)` (CO3Net L358, CCNet L360) wraps `MyDataset` whose `__getitem__` draws a second distinct image (`idx2 != index`) from the same class via `np.random.choice` when `train=True`, and duplicates `idx2 = index` when `train=False` (`models/dataset.py` L133–139 in both repos). **No random seed** (`random`, `numpy`, `torch`, `cudnn`) is set anywhere in either repo.
* **Checkpoint & test intervals:** Best checkpoint (`net_params_best.pth`) updated whenever **training** `epoch_accuracy >= bestacc`; latest weights (`net_params.pth`) + loss/acc curves saved every 10 epochs (`epoch % 10 == 0` or last epoch); periodic snapshots (`epoch_<e>_net_params.pth`) every `save_interval` (`500`); full EER evaluation `test(net)` runs every `test_interval` (`1000`, skipping epoch 0) and once at the end on both `net` and `best_net` (CO3Net `train.py` L396–420; CCNet `train.py` L398–422).

**CO3Net vs CCNet (losses & training):** `loss.py`, `ArcMarginProduct`, `fit()`, optimizer, LR schedule, and `MyDataset` are identical. The only differences are:

| Aspect | CO3Net (`train.py`, `compnet.py`) | CCNet (`train.py`, `ccnet.py`) |
|---|---|---|
| Extra CLI arg | — | `--com_weight` (default `0.8`, L309), passed to `ccnet(..., weight=comp_weight)` L366 |
| Head attribute name | `self.arclayer` (`compnet.py` L282) | `self.arclayer_` (`ccnet.py` L267) |
| Validation loader in main loop | `fit(epoch, net, data_loader_test, phase='testing')` (L384) | `fit(epoch, net, data_loader_train, phase='testing')` (L386 — **bug**: evaluates on train set instead of test set) |

### Rows 12–14 in detail — matching, pairs, EER (S2-09)

Read at the pinned commits (CO3Net `7ba6494`, CCNet `9f1d83d`). `getEER.py`
and `getGI.py` are byte-for-byte identical in the two repositories, and
`train.py::test` (L26–234) is identical too, so every line number below holds
for both unless a repository is named.

**Matching (row 12).** `getFeatureCode` returns the output of the second FC
layer `fc1`, divided by its L2 norm: a 2,048-d `float32` vector with norm 1
(checked with a forward pass of both networks). Dropout and the ArcMargin
head are not used, and neither is the 6,144-d vector of the contrastive loss
(note (f)). The distance is

```
d(z1, z2) = arccos( clip(z1 · z2, −1, 1) ) / π        # 0 = same direction, 0.5 = orthogonal, 1 = opposite
```

Eq. (12) of CO3Net prints `arccos(z1, z2)/π`; the code shows that the comma
stands for the dot product of the normalised vectors. One comparison is one
image against one image: there is no fusion of the enrolled images of a palm,
no score normalisation and no test-time shift or rotation.

**Pairs (row 14).** `test()` evaluates two different sets of pairs and prints
an EER for each. They are easy to confuse because of the messages printed:

| Block in `train.py::test` | Pairs | Printed as | Score file / result folder |
|---|---|---|---|
| A, L134–163 | every **test** image × every **train** image | "Start EER for Test-Test Set!" (L126, wrong: it is test vs. train) | `veriEER/scores_VeriEER.txt` → `veriEER/scores_VeriEER/` |
| B, L202–234 | every unordered pair of two different **test** images | "Real EER of the test set..." | `veriEER/scores_EER_test.txt` → `veriEER/scores_EER_test/` |

A pair is genuine (label 1) if the two palm labels are equal, impostor
(label −1) otherwise; the other hand of the same person is an impostor.
Pair counts, computed from the list files shipped in `data/` (the counts are
the same for both repositories):

| List | Train / test images | Palms | Block A genuine / impostor | Block B genuine / impostor |
|---|---|---:|---:|---:|
| Tongji | 6,000 (session 1) / 6,000 (session 2) | 600 | **60,000 / 35,940,000** | 27,000 / 17,970,000 |
| IITD | 1,380 / 920 | 460 | 2,760 / 1,266,840 | 460 / 422,280 |
| PolyU | 3,780 / 3,780 | 378 | 37,800 / 14,250,600 | 17,010 / 7,125,300 |
| Multispectral, each band | 3,000 / 3,000 | 500 | 18,000 / 8,982,000 | 7,500 / 4,491,000 |

Sec. IV-A of CO3Net states that the training samples are the gallery and the
test samples the queries, and all of its counts equal **block A**. Sec. IV-A
of CCNet only says that session 1 is used for training and session 2 for
testing, but its counts are block A too (note (j)). So the EER to compare with
the tables of both papers is the one in
`scores_VeriEER/rst_eer_th_auc.txt`, first line; not the "Real EER".

What this means for our protocol (S2-11):

* The official protocol is **closed-set**: all 600 test palms are also
  training classes, and the enrolled templates are the very images the network
  was trained on. Our main protocol uses palms that were never seen in
  training, so the two EERs answer different questions and are **not directly
  comparable**. We run the official protocol only to compare with the papers.
  The CCNet paper shows how large the gap can be: its EER on Tongji is
  0.00004 % (Table I), but 2.22 % when the network is trained on PolyU and
  3.22 % when it is trained on IITD (Table X, "cross-ID"; the dataset changes
  there as well, so this is not exactly our protocol).
* The pair rule itself (session 2 probe × session 1 enrolled image, all
  against all) is the same, so S2-11 can keep it.

**EER (row 13).** `getEER.py` splits the scores by label, negates them if the
genuine mean is lower than the impostor mean (so distances become
similarities), calls `sklearn.metrics.roc_curve`, and solves
`1 − x − TPR(x) = 0` with `brentq` on the linearly interpolated ROC. There is
no fixed threshold grid: the thresholds are the observed scores. It then
writes a second estimate, `eer_1/2`, the mean of FAR and FRR at the observed
threshold where they are closest. Differences from `src/palmrec/metrics.py`:

| | Official `getEER.py` | Ours `metrics.eer` |
|---|---|---|
| Score direction | guessed from the two means | explicit argument `is_distance` |
| Thresholds | `roc_curve`, collinear points dropped (scikit-learn default) | every distinct score |
| EER | root of the interpolated ROC (`brentq`) | linear interpolation between the two neighbouring thresholds |
| Second estimate `eer_1/2`, AUC | yes | no |
| TAR@FAR, FAR/FRR at a threshold chosen on other data | no | `tar_at_far`, `threshold_at_far`, `rates_at_threshold` |
| Empty, NaN or infinite scores | not checked | `ValueError` |

Check (2026-12-26): the unmodified `getEER.py` and `metrics.eer` were run on
the same synthetic distances (6,000 genuine, 200,000 impostor, NumPy seed 0;
Python 3.10, scikit-learn 1.7.2; throw-away script, not committed):

| Synthetic case | Official `eer` | Official `eer_1/2` | Ours |
|---|---:|---:|---:|
| overlapping Gaussians | 2.283333 % | 2.284167 % | 2.283333 % |
| few errors | 0.249500 % | 0.249750 % | 0.249500 % |
| scores rounded to 2 decimals (many ties) | 2.368913 % | 2.364083 % | 2.368913 % |
| one genuine pair ranked behind 14 impostors | 0.007000 % | 0.003500 % | 0.007000 % |
| perfect separation | 0 % | 0 % | 0 % |

The EER and its threshold agree in all five cases to the printed precision,
so our numbers can be compared with the official code; quote `eer`, not
`eer_1/2`. With perfect separation both put the threshold exactly on the
largest genuine distance, i.e. with no margin (S2-11 takes this into account).

**How many errors are behind the published EERs.** On Tongji one genuine
error is 1 / 60,000 = 0.00167 %. The 0.0050 % of CO3Net (Table I) therefore
corresponds to 3 genuine pairs out of 60,000. The 0.00004 % of CCNet
(Table I) is *smaller than one genuine error*: it can only come from the
vertical step of the ROC, as in the fourth case above, where FRR falls from
one error to zero. It is then the FAR at that step, about 14 impostors of
35,940,000 (our inference from the counts, not stated by the authors). In the
same way, the 0.00006 % on PolyU is about 9 impostors of 14,250,600, while
the 0.18 % on IITD is about 5 genuine pairs of 2,760. Table III agrees that
the separation on Tongji is not perfect: the largest genuine distance (0.4074)
is above the smallest impostor distance (0.3935).
Differences between methods at this level rest on a handful of pairs, so
a reproduced EER that differs by a few thousandths of a percent is not
evidence of a wrong implementation.

**`getGI.py` (row 14)** prints and saves min, max, mean, standard deviation
and number of pairs of each class (`matching_score_distr.txt`), a 101-bin
histogram (`matching_hist.txt`) and its plot (`GI_curve.png`). Each class is
scaled by **its own** min and max before binning (L103–104), so the bins of the
two curves have different widths: their heights must not be compared. It does
not compute d′; our `metrics.d_prime` gives it from the same scores.

## 2. Known paper ↔ code differences (from the Seminar 1 report, Sec. 4)

Verify each one in the pinned code and replace "TODO" with `file:line`.

| Id | Applies to | Paper says | Code does | Where | Impact / our decision |
|---|---|---|---|---|---|
| (a) | both | plain cross-entropy | **Confirmed.** Both repos attach `ArcMarginProduct(2048, num_classes, s=30, m=0.5, easy_margin=False)` after `Dropout(0.5)` and pass its margin logits to `nn.CrossEntropyLoss()` (in eval mode it returns `s * cosine` without margin) | CO3Net `models/compnet.py` L210–261, L282, L299–300, `train.py` L369, L271; CCNet `models/ccnet.py` L193–244, L267, L279–280, `train.py` L371, L271 | Angular margin enforces tighter intra-class compactness than plain CE and is required to reproduce the papers' EER. **Decision (F-05):** implement `ArcMarginProduct(s=30.0, m=0.5, easy_margin=False)` as the default classification head in `src/palmrec/losses.py` (with plain CE optional via config) and document the gap in report §3 |
| (b) | both | CO3Net (p. 4) lists ψ, γ, σ, u and θ as the parameters learned by the LGFs; CCNet (p. 5162) only says that the filters "optimize the hyperparameters" | **Confirmed.** θ and ψ are `nn.Parameter(..., requires_grad=False)`: θ_k = kπ/N (k = 0…N−1, N = channels), ψ = 0. Only three **scalars per Gabor layer** are learned — σ (init 9.2·r), γ (init 2.0), f = u (init 0.057/r), r = `init_ratio` ∈ {1, 0.5, 0.25} for CB1/CB2/CB3 — shared by all N orientations. Checked numerically (PyTorch 2.x CPU, 2026-12-21): after `backward()`, `theta.grad` and `psi.grad` are `None`; σ, γ, f get non-zero gradients | CO3Net `models/compnet.py` L40–42 (init), L46–47 (γ, σ), **L48 (θ fixed)**, L51 (f), **L52 (ψ fixed)**; CCNet `models/ccnet.py` L39–41, L45–46, **L47**, L50, **L51**. Both are passed to `optim.Adam(net.parameters())` (CO3Net `train.py` L372, CCNet `train.py` L374) but never change | Fixed, evenly spaced θ keeps the "competition over orientations" meaning: channel k always means orientation kπ/N, so the soft-argmax over channels stays an orientation code (as in CompCode). Learnable θ could make two channels drift to the same angle. **Decision (F-02):** `gabor.py::LearnableGabor` reproduces the code (θ, ψ fixed; σ, γ, f learnable, one scalar each per layer), exposes `learn_theta` / `learn_psi` flags defaulting to `False`, and the report states the paper ↔ code gap. Optional ablation (F-12/F-15): `learn_theta=True` |
| (c) | both | not mentioned | **Confirmed.** After building the bank, the mean over the kernel window is subtracted from every filter: `gb = gb - gb.mean(dim=[2,3], keepdim=True)`. Numerically, max \|mean\| over filters = 1.1e-8 (float32 round-off) | CO3Net `models/compnet.py` **L84**; CCNet `models/ccnet.py` **L83** | Zero-DC filter: the response does not depend on the local mean brightness of the ROI, only on texture — exactly the adjustment of PalmCode / Fusion Code ([PC] Eq. 2, see `baselines/fusion_code/README.md` §2). Important for contactless Tongji images with uneven illumination. **Decision (F-02):** kept (`zero_mean=True` default in `gabor.py::LearnableGabor`), unit test checks \|mean\| < 1e-6 |
| (d) | CO3Net | Sec. III-C: w₁ = 0.2, w₂ = 0.8 | **Confirmed.** Both repos default to `--weight1 0.8` (classification) and `--weight2 0.2` (SupCon), combined as `loss = weight1*ce + weight2*ce2`, matching CO3Net Sec. IV-D and CCNet Sec. III-D | CO3Net `train.py` L307–308, L274; CCNet `train.py` L307–308, L274 | Likely a typo in CO3Net Sec. III-C. **Decision:** use `ce_weight: 0.8, supcon_weight: 0.2` in `configs/default.yaml` for reproduction, and test sensitivity (including `0.2 : 0.8`) in the F-11 `w2` sweep |
| (e) | CO3Net (CCNet: same code, paper silent) | Sec. I and III-C: cropping / cutout destroy texture integrity; flipping and rotating destroy orientation information | training applies exactly **one** of four random ops per image: contrast jitter 0.05, `RandomResizedCrop` (scale 0.8–1, square), `RandomPerspective` (0.15, always), `RandomRotation` ±10° (bicubic, centre at top-centre or left-centre). No flipping, no cutout. Test: none | `models/dataset.py` L87–102 (both repos, identical); test branch L78–85 | **Decision (M3): follow the code.** `data/dataset.py` copies these four operations, so that F-09 is trained under the same conditions as the released code; the original-code run of CCNet (S2-03, PR #41) also keeps them. **Open issue, to be stated in the report:** the paper argues against cropping and rotating, yet its released code does both, mildly, and the paper does not say so; we cannot tell which setting produced the published EER. A run without crop / rotation is an optional ablation after F-09. A ±10° rotation is at most half an orientation step for CB1 and CB3 (9 orientations, 20° apart) but up to two steps for CB2 (36 orientations, 5° apart), so its effect on the orientation code may not be negligible there; not measured |
| (f) | CO3Net | Eq. (11) calls z_i only "the features of two samples" and does not say which layer they come from; the FC sizes are not stated either | **Confirmed.** The contrastive loss uses the outputs of **both** FC layers, concatenated (4096 + 2048 = 6144 values) and L2-normalised **once, together**; dropout is applied after this point, so it only affects the classifier. Matching uses the 2048 values alone, normalised on their own. Checked: the last 2048 values of the 6144 have cosine similarity 1 with the matching feature | `models/compnet.py` L296–302 (training), L314–316 (matching); `train.py` L262–264, L272 | The loss is not computed on the vector that is compared at test time: the 4096 part also contributes to the similarity, and its share is not controlled. **Proposed decision (confirm in S2-10):** copy the code; `forward` returns the logits and the 6144 values, a separate method returns the 2048 values |
| (g) | CO3Net | — | **Confirmed.** The class `co3net` lives in `models/compnet.py` (file name of the earlier CompNet) and its docstring still describes and links CompNet | `models/compnet.py` L263–267 | Naming only. Ours is `models/co3net.py`. The old name also breaks CO3Net `inference.py` (§3) |
| (h) | CCNet | Fig. 1 (p. 5163) gives stride 2 for both Gabor layers of every branch (k35n9s2, k17n36s2, k7n9s2), **the same as the code computes**; only the `stride=3` argument in the code is misleading | the `stride` (and `padding`) argument of `CompetitiveBlock_Mul_Ord_Comp` is **ignored**: both Gabor layers are built with a hard-coded `stride=2`, padding `ksize//2`. A 128×128 ROI gives 64×64 (1st order) and 32×32 (2nd order) maps. CO3Net uses the argument: stride 3 then 1 → 43×43 and 43×43 (checked by a forward pass) | CCNet `models/ccnet.py` L141–144 (stride=2), L259–261 (stride=3 passed, unused); CO3Net `models/compnet.py` L176–177 | Must be copied **as the code does it** to get the FC input size 13,152 (`ccnet.py` L263); with stride 3 the concatenated feature would be 5,232 (checked), so `fc` would fail. `gabor.py` takes `stride`/`padding` explicitly; `ccnet.py` (M5) passes 2 |
| (i) | both | CCNet: "2nd-order" texture = Gabor applied to the 1st-order response | the 2nd Gabor layer has `channel_in = N`, but its kernel is **the same 2-D Gabor for every input channel** (coordinates repeated over `channel_in`, θ only per output channel). So it equals one Gabor bank applied to the **sum over channels** of the 1st-order response (verified: kernel slices identical across the 9 input channels). CCNet feeds the raw 1st-order response (not the softmax output) into it; CO3Net feeds the coordinate-attention output | CCNet `models/ccnet.py` L65–66 (repeat over `channel_in`), L143–144, L167 → L179; CO3Net `models/compnet.py` L66–67, L177, L193–196 | Cheaper than a full N×N bank (still 3 learnable scalars). Consequence: the 2nd order cannot weight orientations of the 1st order separately. `gabor.py` must reproduce it (kernel `[N_out, N_in, k, k]` built by repeating one `[N_out, 1, k, k]` bank) |
| (j) | CCNet | No matching formula: Eq. (1)–(6) cover the network and the loss only. Sec. IV-A gives the pair counts, but for IITD it prints "1,266,840 genuine" and "2,760" for the other class, and for the multispectral data it speaks of 600 palms | Same `arccos(cos)/π` as CO3Net (row 12). The list files give IITD 2,760 genuine / 1,266,840 impostor and 500 palms per band; the paper's multispectral counts (18,000 / 8,982,000) also need 500 palms | `train.py::test` L140–148; list files in `data/` | The two IITD counts are swapped in the paper: use the ones in "Rows 12–14 in detail". Cite CO3Net Eq. (12), or the code, for the distance. The mean impostor distance of about 0.50 in Table III fits `arccos(cos)/π`, where orthogonal vectors give 0.5 |
| (k) | CO3Net | Sec. III-B, Eq. (8): **two** learnable normalisation factors α and β modulate the features before the softmax | Same formula, but **β cannot change the result**: it subtracts the same value from every channel, and the factor e^(−αβ) cancels between numerator and denominator. Checked: β = 5 instead of 0 changes the output by < 1e-6, and the gradient of β is zero up to rounding, while α receives a normal gradient | `models/compnet.py` L184, L199, L201 | A property of Eq. (8) itself, not a coding error. Only α matters; it sets how close the softmax is to a hard argmax. **Proposed decision (confirm in F-03):** keep β so that the layers match the original, and mention this in the report |
| (l) | CO3Net | Sec. III-B, Eq. (4): δ in the coordinate attention block is the **ReLU** function | the activation is **h-swish**, x · ReLU6(x + 3) / 6 | `models/compnet.py` L97–111, L123, L138 | Taken over from the released code of Hou et al. (CVPR 2021), whose paper only says "non-linear activation function". Small effect expected, not measured. **Proposed decision (confirm in F-03):** h-swish, as in the code |
| (m) | CCNet | Sec. IV-A: initial learning rate `0.01`, batch size `512` | CLI defaults are `--lr 0.001` and `--batch_size 1024` (identical to CO3Net) | CCNet `train.py` L304 (`--batch_size`), L313 (`--lr`), L374 (`Adam`) | Training hyper-parameters in the code differ from the paper text. **Decision:** follow the code defaults (`lr=0.001`, `batch_size=1024` or VRAM-adjusted) in `configs/default.yaml` for reproduction and report the paper ↔ code discrepancy |

## 3. Undocumented implementation details

List here anything the code does that neither paper mentions (initialisation,
normalisation constants, batch sampler that forces ≥ 1 same-class pair,
LR schedule details, evaluation pairing, …), with `file:line` and why it
was likely chosen.

### Matching and evaluation (S2-09)

| Detail | Where | Probable reason |
|---|---|---|
| The scalar product is **clipped to [−1, 1]** before `arccos`, and everything stays in `float32` | `train.py` L140–141 (both) | Rounding can give 1.0000001, for which `arccos` is NaN. Side effect: near d = 0 the distance moves in steps, the smallest non-zero value being 1.1e-4 (measured); irrelevant for a threshold far from 0. `matching.py` should clip too |
| `test()` prints **two EERs** from different pairs, and the message of the first one is wrong | `train.py` L126, L202 (both) | Probably left over from development. Use block A to compare with the paper (see "Rows 12–14 in detail") |
| Wrong rank-1 matches are **saved as unblurred palm images** in `veriEER/rank1_hard/` | `train.py` L185–193 (both); CCNet `inference.py` | Debugging help. For S2-02 / S2-03: this folder is biometric data and must never be committed or shown |
| Output paths are joined with `+`, and `getGI.py` / `getEER.py` are started with `os.system`, whose return code is ignored | `train.py` L150–163, L226–234 (both) | Quick scripting. For S2-02 / S2-03: `--path_rst` needs a trailing `/`, the command must be run from inside the submodule, and a missing EER file is the only sign that the script failed |
| CO3Net `inference.py` **cannot run** at the pinned commit: `from models import compnet` imports the module, not the class, so L19 raises `TypeError: 'module' object is not callable` (reproduced) | CO3Net `inference.py` L6, L19; class name `co3net` in `models/compnet.py` | Left over from the earlier CompNet repository. Evaluate CO3Net through `train.py::test`, or with a patch in `third_party/patches/` |
| CCNet `inference.py` loads the checkpoint with `strict=False` | CCNet `inference.py` L99 | Probably to accept checkpoints with other layer names. Risk for S2-03: missing or renamed weights are ignored silently and stay random; print the value returned by `load_state_dict` and check that both lists are empty |

### Other components

| Detail | Where | Probable reason |
|---|---|---|
| **No activation between the two FC layers** of CO3Net: `fc1` is applied directly to the output of `fc` | CO3Net `compnet.py` L296–297, L314–315 | Not in the paper. The 2048-d embedding is therefore a purely linear function of the 17,328 branch features; the extra layer mainly provides the 4096 values used by the contrastive loss (note (f)) |
| **No activation after the convolutions** that follow the softmax (5 × 5 conv → max pooling → 1 × 1 conv) | CO3Net `compnet.py` L204–206 | Fig. 1 shows the same layers without an activation. After the softmax, max pooling is the only non-linear step before the margin head |
| With the initial values, the "soft" competition is **almost a hard argmax** in the two larger branches: the mean of the largest channel weight is 0.85 (CB1), 0.98 (CB2) and 0.40 (CB3), against 0.11 / 0.03 / 0.11 for equal weights. Measured on four Tongji ROIs, untrained network, seed 0 | CO3Net `compnet.py` L183, L199–201 | The Gabor kernels are not normalised, so the responses are large for the larger kernels (up to about 7,000 / 2,400 / 23) while α starts at 1. Training may change this; not checked on a trained model |
| **Gabor formula differs from the textbook form, but matches Eq. (1) of both papers** (checked in the PDFs, 2026-12-26): code computes `-exp(-0.5·((γ·x_θ)² + y_θ²) / (8σ²)) · cos(2π f x_θ + ψ)`. So (1) γ multiplies **x_θ** (the direction of the wave), not y_θ; (2) the variance term is 8σ² (envelope std = √8·σ ≈ 2.83σ along y_θ, 2.83σ/γ along x_θ); (3) there is a leading **minus** sign; (4) only the real (cosine) part is used | CO3Net `compnet.py` L77–82; CCNet `ccnet.py` L76–81 | (3): with ψ = 0 the kernel centre is negative, so a **dark** palm line on brighter skin gives a **positive** response, and the softmax competition (max over orientations) picks the orientation of the darkest line, as in CompCode. (1)–(2) are re-parameterisations, probably inherited from the same authors' earlier CompNet code; they do not change what the layer can represent, but the learned σ, γ cannot be compared directly with values from other papers |
| **Initial values** σ = 9.2·r, f = 0.057/r, γ = 2, with r = 1, 0.5, 0.25 for CB1/CB2/CB3 (kernel 35/17/7) | CO3Net `compnet.py` L40–42, L274–276; CCNet `ccnet.py` L39–41, L259–261 | Multi-scale bank: each smaller branch halves the scale (wavelength 1/f = 17.5, 8.8, 4.4 px) and its kernel. Each kernel spans about 2 wavelengths (35/17.5, 17/8.8, 7/4.4) |
| **Envelope is truncated by the kernel window**: along y_θ the envelope std (2.83σ = 26 / 13 / 6.5 px) is larger than the half-window (17 / 8 / 3 px) in all three branches at initialisation | follows from L40–42 + kernel sizes | Not documented. The filter acts almost like a windowed cosine across the line direction; σ can still learn to shrink. Relevant when interpreting learned σ (report §3) |
| One σ, γ, f **shared by all orientations** of a layer (scalars); θ_k = kπ/N | CO3Net `compnet.py` L46–52; CCNet `ccnet.py` L45–51 | Keeps the N filters identical up to rotation, so the competition compares orientations only, not different filter shapes; only 3 Gabor parameters per layer (18 in each network) |
| The kernel is **rebuilt at every forward pass** from (σ, γ, f, θ, ψ) and stored in `self.kernel` | CO3Net `compnet.py` L89–95; CCNet `ccnet.py` L88–94 | Required so gradients flow to σ, γ, f; cost is negligible next to the conv. `self.kernel` keeps the last kernel for visualisation |
| **ROI size 128 × 128, grayscale** is fixed by the loader (`imside=128`, `outchannels=1`); `Resize(128)` is a no-op on the Tongji ROIs, which are already 128 × 128 | `models/dataset.py` L66, L81, L89; `train.py` L355–356 (CO3Net), L357–358 (CCNet) | Neither paper states the input size. Our 11K Hands ROIs (F-18) are also 128 × 128, so the same networks and FC sizes apply |
| **Per-image normalisation** `NormSingleROI`: zero mean / unit std computed over the pixels with value > 0 only; pixels equal to 0 stay 0 | `models/dataset.py` L11–47 (mask L33, L37–40) | Removes global brightness / contrast differences between contactless captures. Excluding zeros ignores black borders of the ROI and the black corners created by rotation / perspective; after normalisation those corners equal the image mean. Not in either paper |
| **Labels are palms, not persons**: label = (N − 1) // 10 for file `N.bmp` (600 classes for Tongji); left and right palm of one person are different classes | `data/genText.py` L16–18; list files `data/*_Tongji.txt` | Same as the papers' "600 palms". `--id_num` defaults to **378** (`train.py` L309 CO3Net, L310 CCNet) and must be set to 600 for Tongji, otherwise the classifier has too few outputs |
| `genText.py` does **not** reproduce the shipped lists: it writes `test_right.txt` (not `test_Tongji.txt`) and paths `../TongJi/…` (the lists contain `./TongJi/…`) | `data/genText.py` L4–5, L24 vs `data/train_Tongji.txt`, `data/test_Tongji.txt` | Leftover script; the committed lists are the reference. Both repos ship identical Tongji lists (checked with `diff`) |
| **`RandomRotation(..., resample=Image.BICUBIC)`**: the `resample` argument was deprecated in torchvision 0.12 and **removed in 0.14** (checked in the 0.12 / 0.13 / 0.14 wheels) | `models/dataset.py` L95–96 (both repos) | On any current PyTorch (Kaggle, Colab) `MyDataset(train=True)` raises `TypeError` before training starts; evaluation only (`train=False`) still works. Fix as a patch in `third_party/patches/`: `interpolation=T.InterpolationMode.BICUBIC` (same behaviour). Affects S2-02, S2-03, S2-13 |
| Second view drawn by scanning all labels at every call (`np.array(self.images_label) == label`, labels kept as strings) | `models/dataset.py` L131–135 | Simple but O(N) per sample; fine for 6,000 images. Our loader can pre-index samples per palm |
| `if c is not 1` (identity test on an int) | `models/dataset.py` L27 | Works in CPython but gives a `SyntaxWarning` on Python ≥ 3.8; harmless |
| CCNet `SELayer` applies `AdaptiveAvgPool2d(1)` to `(b, c, h, w)` → `(b, c, 1, 1)`, flattens to `(b, c)`, and passes through 2 linear layers (`Linear(c, c // reduction, bias=False)` → `ReLU` → `Linear(c // reduction, c, bias=False)` → `Sigmoid`) with `reduction=1` (so `c → c → c`). `forward` reshapes the weights to `(b, c, 1, 1)` and element-wise multiplies them with input `x` | CCNet `models/ccnet.py` L96–111 | `SELayer` reweights orientation/channel responses via channel attention; `reduction=1` avoids shrinking small `n_competitor` channel counts (`9`, `36`, `9`) |
| **No custom `BatchSampler` — same-class pairing is inside `MyDataset.__getitem__`**: when `train=True`, draws a second distinct image (`idx2 != index`) of the same label via `np.random.choice`; when `train=False`, sets `idx2 = index` | CO3Net & CCNet `models/dataset.py` L133–139 | Guarantees every sample has at least one same-class positive pair in `SupConLoss` even with `DataLoader(..., shuffle=True)`. Note: loops forever if any training class has only 1 sample |
| **View-2 classification logits (`output2`) are computed and discarded**: `fit()` runs `output2, fe2 = model(data_con, target)` but only applies `nn.CrossEntropyLoss` to view 1 (`criterion(output, target)`); both `fe1` and `fe2` go to `SupConLoss` | CO3Net & CCNet `train.py` L262–272 | Simpler loss computation (avoids doubling CE on two views of the same anchor batch), though `arclayer` still runs on view 2 unnecessarily. Decide in F-06 whether to keep single-view CE for exact reproduction |
| **No random seed set anywhere** (`random`, `numpy`, `torch`, `cudnn`) | CO3Net & CCNet `train.py` (absent) | Omitted by upstream authors; makes official runs non-deterministic. Our `scripts/train.py` will enforce seeding via `palmrec.utils.set_seed` (F-06) |
| **Best checkpoint chosen by training accuracy (`>=`)**, not validation loss/EER; CCNet also passes `data_loader_train` to the validation `fit()` call | CO3Net `train.py` L384, L396–399; CCNet `train.py` L386, L398–401 | Closed-set training saturates train accuracy to 100%, so `>=` keeps overwriting `best_net` with the latest 100%-acc epoch; CCNet's `data_loader_train` on L386 is a copy-paste bug. Our `scripts/train.py` will select checkpoints on the **val** split (F-06) |
| **CLI `type=str` bug on `--test_interval` / `--save_interval`** and **epoch loss divided by `len(dataset)`** (number of samples) instead of `len(data_loader)` (number of batches) | CO3Net `train.py` L288–289, L315–316; CCNet `train.py` L288–289, L316–317 | Passing `--test_interval` or `--save_interval` on CLI raises `TypeError` in `epoch % args.test_interval`; dividing summed batch means by `len(dataset)` scales logged loss down by `1 / batch_size` |
