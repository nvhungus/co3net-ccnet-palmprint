# Run report: original CO3Net

| Item | Value |
|---|---|
| Who / date | M3 Gia Bảo, 2026-12-28 |
| Code | `third_party/CO3Net` at commit `7ba6494` + `third_party/patches/co3net-torchvision-interpolation.patch` (2 lines) |
| Machine | Kaggle Notebook: Tesla T4 (14.6 GB usable; the code uses one GPU), 4 CPU cores, Linux 6.18. CPU model and RAM not recorded |
| Environment | Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, CUDA 13.0 (the Kaggle image, not our `requirements-lock.txt`) |
| Dataset / protocol | Tongji, official `train_Tongji.txt` / `test_Tongji.txt`, unmodified: session 1 = training set and gallery (6,000 images), session 2 = probes (6,000 images), 600 palms |
| Command | `python train.py --batch_size 1024 --epoch_num 300 --id_num 600 --train_set_file ./data/train_Tongji.txt --test_set_file ./data/test_Tongji.txt --des_path /kaggle/working/checkpoint/ --path_rst /tmp/s2_02/rst/` |
| Changes vs. paper | Epochs 3000 (default of the code; the paper states no number) -> 300, to fit one 12-hour Kaggle session. Everything else is the default of the code: batch 1024, Adam, learning rate 0.001, loss weights 0.8 / 0.2, temperature 0.07 |
| Seed | Not fixed (`train.py` sets none), one run |
| Wall-clock time | 7.49 h: training about 6.9 h (83 s per epoch), evaluation about 17 min per model, two models |
| Result | **EER = 0.0307 %** (paper, Table I: 0.0050 %), rank-1 = 99.967 % |

## Results in detail

`train.py` evaluates two models at the end: "Best" (highest **training**
accuracy, here epoch index 298; the test set plays no part in this choice) and
"Last" (epoch index 299).

| Comparison | Pairs (genuine / impostor) | Best | Last | Paper |
|---|---|---|---|---|
| **Session 2 vs. session 1** (first EER printed) | 60,000 / 35,940,000 | **0.0307 %** | 0.0327 % | 0.0050 % |
| Session 2 vs. session 2 ("Real EER") | 27,000 / 17,970,000 | 0.0013 % | 0.0007 % | not reported |
| Rank-1, session 2 vs. session 1 | 6,000 probes | 99.967 % | 99.950 % | - |

* Only the first row is comparable with the paper: the pair counts are the
  ones the paper gives for Tongji. The second row compares images of the same
  session, which is easier, and must not be quoted as "better than the paper".
* At the EER threshold (distance 0.425), 0.0307 % is about 18 rejected genuine
  pairs out of 60,000; the paper's 0.0050 % is 3 pairs.
* Our EER is about 6 times that of the paper. The most likely reason is the
  shorter training: 300 epochs are 1,800 weight updates instead of 18,000, and
  the training accuracy was still rising at the end (97.6 % at epoch 290).
  This was not tested. The missing seed and the newer PyTorch version may also
  contribute.

## Problems met and how they were solved

- **`RandomRotation(resample=...)`** no longer exists in current torchvision
  (`models/dataset.py` L95-96). Replaced by `interpolation=` with the same
  bicubic mode in `co3net-torchvision-interpolation.patch`. No other change to
  the original code was needed.
- **Dataset path**: the official lists point to `./TongJi/session1|session2/`.
  A symbolic link named `TongJi` to the dataset folder was enough, so the lists
  and the code did not have to be edited. The images were uploaded as a
  **private** Kaggle dataset (`docs/environment.md` §5).
- **Internet off in Kaggle**: cloning the repository failed with
  `Could not resolve host: github.com` until the Internet option was enabled.
- **Palm images in the output**: `test()` saves wrong rank-1 matches as
  unblurred images in `rank1_hard/`. `--path_rst` was set to `/tmp`, and only
  numbers and plots were copied to the notebook output.

## Observations useful for the code <-> paper mapping

- **Memory**: batch 1024 (two views per image) peaks at 11.2 GB of allocated
  GPU memory, so it fits a 16 GB GPU but not an 8 GB one.
- **Learning rate**: `StepLR(500, 0.8)` never takes effect in a 300-epoch run;
  the learning rate stays at 0.001.
- **Training accuracy is lower than test accuracy** (97.6 % vs. 99.95 % at epoch
  290). This is expected: during training the ArcFace margin and the
  augmentation make the task harder; neither is applied at test time.
- **Slow data loading**: `MyDataset.__getitem__` converts the full list of 6,000
  labels to an array for every image (L131, L135). Converting it once made
  loading about 1.4 times faster in a local test on a laptop CPU, with identical
  output for 100 images under the same seed. It was not used in this run, but is
  worth doing in our own `PalmprintDataset` (F-01).
- **For F-09**: compare our re-implementation with this run at the same number of
  epochs (300), or train both longer; 0.0307 % is not a converged reference.
