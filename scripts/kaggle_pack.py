"""Pack repository code for Kaggle (Internet OFF) and verify GPU / benchmark.

Two workflows are supported in one script:
1. Local packaging (before uploading to a Private Kaggle Dataset):
       python scripts/kaggle_pack.py --out palmrec-code.tar.gz

   Bundles only source code, configs, split lists, scripts, baselines, and
   dependency manifests. Biometric data (`data/`), model weights
   (`checkpoints/`), results, git metadata, reports, caches, and secrets
   (`.env*`) are strictly excluded.

2. Kaggle GPU verification and dummy forward/backward benchmark:
       python scripts/kaggle_pack.py --verify --bench --batch-size 1024

   Prints Python / PyTorch / CUDA versions, validates every visible CUDA
   device with a small matmul (`ok`), and times a dummy CNN forward +
   backward pass at `(batch_size, 1, 128, 128)` matching the CO3Net / CCNet
   ROI input size.
"""

from __future__ import annotations

import argparse
import platform
import sys
import tarfile
import time
from pathlib import Path

INCLUDE_DIRS: tuple[str, ...] = (
    "src/palmrec",
    "configs",
    "splits",
    "scripts",
    "baselines",
)

INCLUDE_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.txt",
    "requirements-lock-kaggle.txt",
    "README.md",
)

EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        "data",
        "checkpoints",
        "results",
        "third_party",
        "report",
        ".git",
        ".github",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        ".idea",
        ".vscode",
    }
)

EXCLUDE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".bmp",
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".pth",
        ".pt",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".npz",
        ".npy",
        ".h5",
        ".hdf5",
        ".pyc",
        ".pyo",
        ".tar",
        ".gz",
        ".zip",
    }
)


def _is_excluded(rel_path: Path) -> bool:
    """Return True if *rel_path* must never enter the Kaggle code archive."""
    for part in rel_path.parts:
        if part in EXCLUDE_DIR_NAMES:
            return True
        if part.startswith(".env"):
            return True
    if rel_path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    return False


def collect_pack_files(repo_root: Path) -> list[Path]:
    """Return sorted relative file paths to include in the Kaggle archive."""
    root = repo_root.resolve()
    selected: list[Path] = []

    for rel_file in INCLUDE_FILES:
        path = root / rel_file
        if path.is_file():
            rel = path.relative_to(root)
            if not _is_excluded(rel):
                selected.append(rel)

    for rel_dir in INCLUDE_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if not _is_excluded(rel):
                selected.append(rel)

    return sorted(set(selected))


def pack_repo(repo_root: Path, out_path: Path) -> tuple[int, int]:
    """Create a `.tar.gz` archive of *repo_root* code at *out_path*.

    Returns `(file_count, archive_bytes)`.
    """
    root = repo_root.resolve()
    out = out_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    files = collect_pack_files(root)
    with tarfile.open(out, mode="w:gz") as tar:
        for rel in files:
            tar.add(root / rel, arcname=rel.as_posix())

    return len(files), out.stat().st_size


def build_dummy_model(in_channels: int = 1, num_classes: int = 600):
    """Build a lightweight CNN matching the `(B, 1, 128, 128)` ROI input."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(128, num_classes),
    )


def verify_gpus() -> int:
    """Print PyTorch / CUDA info and smoke-test every visible GPU.

    Returns 0 if CUDA is available and all GPUs pass, else 1.
    """
    import torch

    print(f"python: {platform.python_version()}")
    print(f"torch:  {torch.__version__}")
    print(f"cuda:   {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("[error] torch.cuda.is_available() is False")
        return 1

    count = torch.cuda.device_count()
    print(f"gpus:   {count}")
    all_ok = True
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        vram_gib = props.total_memory / (1024**3)
        cc = f"{props.major}.{props.minor}"
        try:
            device = torch.device(f"cuda:{idx}")
            a = torch.randn((64, 64), device=device)
            b = torch.randn((64, 64), device=device)
            c = a @ b
            torch.cuda.synchronize(device)
            _ = float(c[0, 0].item())
            status = "ok"
        except Exception as exc:  # pragma: no cover - hardware failure path
            status = f"FAIL ({exc})"
            all_ok = False
        print(f"gpu {idx}: {props.name} | cc={cc} | vram={vram_gib:.1f} GiB | {status}")

    return 0 if all_ok else 1


def run_benchmark(
    batch_size: int = 1024,
    channels: int = 1,
    image_size: int = 128,
    num_classes: int = 600,
    warmup: int = 3,
    steps: int = 10,
    use_amp: bool = False,
) -> int:
    """Run a timed dummy forward + backward pass on available CUDA GPUs."""
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        print("[error] benchmark requires a CUDA GPU")
        return 1

    gpu_count = torch.cuda.device_count()
    device = torch.device("cuda:0")

    model: nn.Module = build_dummy_model(in_channels=channels, num_classes=num_classes).to(device)
    if gpu_count > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn((batch_size, channels, image_size, image_size), device=device)
    y = torch.randint(0, num_classes, (batch_size,), device=device)

    model.train()

    def _step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        _step()
    torch.cuda.synchronize()

    for idx in range(gpu_count):
        torch.cuda.reset_peak_memory_stats(idx)

    t0 = time.perf_counter()
    for _ in range(steps):
        _step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / max(steps, 1)) * 1000.0
    imgs_per_sec = (batch_size * steps) / max(elapsed, 1e-9)

    print(
        f"bench: batch={batch_size} shape=({channels},{image_size},{image_size}) "
        f"gpus={gpu_count} amp={use_amp} | {ms_per_step:.2f} ms/step ({imgs_per_sec:.0f} img/s)"
    )
    for idx in range(gpu_count):
        peak_alloc_mb = torch.cuda.max_memory_allocated(idx) / (1024**2)
        peak_res_mb = torch.cuda.max_memory_reserved(idx) / (1024**2)
        print(
            f"gpu {idx} peak memory: allocated={peak_alloc_mb:.1f} MiB "
            f"({peak_alloc_mb / 1024:.2f} GiB), reserved={peak_res_mb:.1f} MiB"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root to pack (default: parent of scripts/)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write code-only .tar.gz archive to this path for Kaggle upload",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="print torch/CUDA versions and run a smoke test on every GPU",
    )
    ap.add_argument(
        "--bench",
        action="store_true",
        help="run a dummy CNN forward + backward benchmark on GPU",
    )
    ap.add_argument("--batch-size", type=int, default=1024, help="benchmark batch size")
    ap.add_argument("--image-size", type=int, default=128, help="benchmark square ROI size")
    ap.add_argument("--channels", type=int, default=1, help="benchmark input channels")
    ap.add_argument("--warmup", type=int, default=3, help="benchmark warmup steps")
    ap.add_argument("--steps", type=int, default=10, help="benchmark timed steps")
    ap.add_argument("--amp", action="store_true", help="enable fp16 autocast during benchmark")
    args = ap.parse_args(argv)

    if args.out is None and not args.verify and not args.bench:
        ap.print_help()
        return 0

    exit_code = 0
    if args.out is not None:
        count, size = pack_repo(args.repo_root, args.out)
        print(f"packed {count} files -> {args.out} ({size / 1024:.1f} KiB)")

    if args.verify:
        rc = verify_gpus()
        exit_code = max(exit_code, rc)

    if args.bench and exit_code == 0:
        rc = run_benchmark(
            batch_size=args.batch_size,
            channels=args.channels,
            image_size=args.image_size,
            warmup=args.warmup,
            steps=args.steps,
            use_amp=args.amp,
        )
        exit_code = max(exit_code, rc)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
