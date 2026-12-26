# Run report: original CCNet

| Item | Value |
|--- |---|
| Who / date | ChungDat, 2026-12-26 |
| Code | `third_party/CCNet` at commit `9f1d83d` + `third_party/patches/ccnet-worktree-compatibility.patch` |
| Machine | NVIDIA GeForce RTX 3050 4 GB, 12th Gen Intel Core i5-12500H, 16 GB RAM, CachyOS |
| Environment | Python 3.10, PyTorch 2.14+cu130, CUDA 13.5 |
| Dataset / protocol | Tongji, official `train_Tongji.txt` / `test_Tongji.txt` (600 classes) |
| Command | `cd third_party/CCNet`<br>`python data/genText.py`<br>`python train.py --batch_size 16 --epoch_num 5 --id_num 600 --train_set_file data/train_Tongji.txt --test_set_file data/test_Tongji.txt --des_path ../../checkpoints/original_ccnet/my_run --path_rst ../../checkpoints/original_ccnet/my_run/results/`<br>`python inference.py --batch_size 16 --id_num 600 --source_id_num 600 --train_set_file data/train_Tongji.txt --test_set_file data/test_Tongji.txt --path_rst ../../checkpoints/original_ccnet/my_run/results/ --check_point ../../checkpoints/original_ccnet/my_run/net_params_best.pth` |
| Changes vs. paper  | Epochs `3000 -> 5`, batch size `1024 -> 16` (5-epoch smoke run on a 4 GB VRAM GPU to verify environment and module compatibility) |
| Seed | Not fixed (no seed set in `train.py` or `inference.py`) |
| Wall-clock time | Not recorded |
| Result | EER = `17.61024 %` (block A) (paper EER: `0.00004 %`; expected gap from 5-epoch smoke run) |

## Problems met and how they were solved

- **Worktree & dataset paths**: Upstream scripts assumed dataset files and outputs lived relative to `third_party/CCNet/`. Updated paths in `data/genText.py` and scripts via `ccnet-worktree-compatibility.patch` to point to `../../data/tongji/` and root `checkpoints/` / `results/`.
- **Deprecated DataLoader / transform arguments**: Replaced deprecated arguments in `models/dataset.py` / DataLoader calls for compatibility with the current PyTorch environment.
- **4 GB VRAM OOM during inference**: Upstream `inference.py` hardcoded `batch_size = 1024` and ran feature extraction without `torch.no_grad()`. Switched to `--batch_size` (`16`) and wrapped inference loops in `torch.no_grad()`.

## Observations useful for the code <-> paper mapping
- The pretrained weights for Tongji can be downloaded from [Tongji](https://drive.google.com/file/d/1Kj6Q1eCpkbCbfPVSqTZHGV9Y_H1uToEM/view?usp=drive_link), then run
```bash
python inference.py --batch_size 16 --id_num 600 --source_id_num 600 --train_set_file data/train_Tongji.txt --test_set_file data/test_Tongji.txt --path_rst ../../checkpoints/original_ccnet/pretrained/results/ --check_point [pretrained-weights-path]
```
- The released pretrained Tongji weights results in same EER as the paper reports (0.00004%).
