# Run report: <original CO3Net | original CCNet | ...>

Copy this file to `docs/run_reports/<name>.md` (e.g. `original_co3net.md`).

| Item | Value |
|---|---|
| Who / date | |
| Code | `third_party/<repo>` at commit `<hash>` + patches: |
| Machine | GPU model / VRAM, CPU, RAM, OS |
| Environment | Python, PyTorch, CUDA versions |
| Dataset / protocol | e.g. Tongji, official `train_Tongji.txt` / `test_Tongji.txt` |
| Command | `python train.py ...` |
| Changes vs. paper | e.g. epochs 3000 -> 300, batch 1024 -> 256 (why) |
| Seed | |
| Wall-clock time | |
| Result | EER = __ % (paper: __ %) |

## Problems met and how they were solved

## Observations useful for the code <-> paper mapping
