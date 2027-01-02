"""Pack a Git commit for Kaggle (Internet OFF) and verify GPU / benchmark.

Two workflows are supported in one script:
1. Local packaging from a Git commit (never the dirty working tree):
       python scripts/kaggle_pack.py --out palmrec-code.tar.gz
       python scripts/kaggle_pack.py --ref main --include-third-party --out palmrec-code.tar.gz

   Uses `git archive <ref>` so uncommitted edits and untracked files are never
   packed, and writes `COMMIT.txt` (full hash, commit date, whether the commit
   is in `origin/main`) into the archive. Optionally bundles `third_party/`
   submodules at their exact pinned commits plus `third_party/patches/`.

2. Kaggle GPU verification and single-GPU dummy forward/backward benchmark:
       python scripts/kaggle_pack.py --verify --bench --gpu 0 --batch-size 1024

   Prints Python / PyTorch / CUDA versions, validates every visible CUDA
   device (`ok`), and times a single-GPU (one GPU per process, no
   DataParallel) dummy CNN forward + backward pass at `(batch_size, 1, 128, 128)`.
"""

from __future__ import annotations

import argparse
import io
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path

INCLUDE_PATHS: tuple[str, ...] = (
    "src/palmrec",
    "configs",
    "splits",
    "scripts",
    "baselines",
    "pyproject.toml",
    "requirements.txt",
    "requirements-lock-kaggle.txt",
    "README.md",
)

THIRD_PARTY_EXTRA_PATHS: tuple[str, ...] = (
    "third_party/patches",
    "third_party/README.md",
)

FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset(
    {
        "data",
        "checkpoints",
        "results",
        "report",
        ".git",
        "__pycache__",
        ".pytest_cache",
    }
)

FORBIDDEN_SUFFIXES: frozenset[str] = frozenset(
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
    }
)


SUBMODULE_FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
    }
)


def _git(repo_root: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=text,
    )


def _is_forbidden_member(name: str, *, is_submodule: bool = False) -> bool:
    """Return True if *name* must not enter the archive.

    For third_party submodules, filter by suffix (images/weights) and secrets,
    NOT by the `data/` directory name, because upstream CO3Net/CCNet store
    their official `train_Tongji.txt` / `test_Tongji.txt` lists under `data/`.
    """
    rel = Path(name)
    forbidden_dirs = SUBMODULE_FORBIDDEN_DIR_NAMES if is_submodule else FORBIDDEN_DIR_NAMES
    for part in rel.parts:
        if part in forbidden_dirs or part.startswith(".env"):
            return True
    if rel.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def _resolve_commit_info(repo_root: Path, ref: str) -> tuple[str, str, bool]:
    """Return `(full_hash, iso_date, in_origin_main)` for *ref*."""
    full_hash = _git(repo_root, "rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()
    commit_date = _git(repo_root, "show", "-s", "--format=%cI", full_hash).stdout.strip()

    anc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", full_hash, "origin/main"],
        capture_output=True,
    )
    in_origin_main = anc.returncode == 0
    return full_hash, commit_date, in_origin_main


def _existing_ref_paths(repo_root: Path, ref: str, candidates: tuple[str, ...]) -> list[str]:
    """Filter *candidates* to paths that exist in commit *ref*."""
    existing: list[str] = []
    for path in candidates:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"{ref}:{path}"],
            capture_output=True,
        )
        if res.returncode == 0:
            existing.append(path)
    return existing


def _pinned_third_party_submodules(repo_root: Path, ref: str) -> list[tuple[str, str]]:
    """Return `[(submodule_path, pinned_sha), ...]` under `third_party/` at *ref*."""
    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", ref, "third_party/"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return []

    submodules: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        # Format: "<mode> <type> <object>\t<path>"
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[0] == "160000" and parts[1] == "commit":
            submodules.append((path, parts[2]))
    return submodules


def _copy_tar_bytes_into(
    raw_tar: bytes,
    dst: tarfile.TarFile,
    seen: set[str],
    skip_forbidden: bool = True,
    is_submodule: bool = False,
) -> int:
    """Copy non-directory members from an in-memory tar stream into *dst*."""
    added = 0
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as src:
        for member in src.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            if not name or name in seen:
                continue
            if skip_forbidden and _is_forbidden_member(name, is_submodule=is_submodule):
                continue
            extracted = src.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = member.mode
            info.mtime = member.mtime
            dst.addfile(info, io.BytesIO(data))
            seen.add(name)
            added += 1
    return added


def pack_repo(
    repo_root: Path,
    out_path: Path,
    ref: str = "HEAD",
    include_third_party: bool = False,
) -> tuple[int, int]:
    """Create a `.tar.gz` archive from Git commit *ref* (never the working tree).

    Adds `COMMIT.txt` with the full commit hash, commit date, and whether the
    commit is in `origin/main`. When *include_third_party* is True, also bundles
    `third_party/` submodules at their exact pinned commits plus patches.

    Returns `(file_count, archive_bytes)`.
    """
    root = repo_root.resolve()
    out = out_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    full_hash, commit_date, in_origin_main = _resolve_commit_info(root, ref)

    candidates = INCLUDE_PATHS + (THIRD_PARTY_EXTRA_PATHS if include_third_party else ())
    paths = _existing_ref_paths(root, full_hash, candidates)
    if not paths:
        raise RuntimeError(f"No packable paths found in commit {full_hash}")

    main_tar = _git(root, "archive", "--format=tar", full_hash, "--", *paths, text=False).stdout

    submodules: list[tuple[str, str]] = []
    sub_tars: list[bytes] = []
    if include_third_party:
        submodules = _pinned_third_party_submodules(root, full_hash)
        for sub_path, sub_sha in submodules:
            sub_dir = root / sub_path
            if not sub_dir.is_dir():
                raise RuntimeError(
                    f"Submodule {sub_path} is not initialized. "
                    "Run `git submodule update --init --recursive` first."
                )
            sub_tar = _git(
                sub_dir,
                "archive",
                "--format=tar",
                f"--prefix={sub_path.rstrip('/')}/",
                sub_sha,
                text=False,
            ).stdout
            sub_tars.append(sub_tar)

    commit_lines = [
        f"ref: {ref}",
        f"commit: {full_hash}",
        f"date: {commit_date}",
        f"in_origin_main: {'yes' if in_origin_main else 'no'}",
        f"include_third_party: {'yes' if include_third_party else 'no'}",
    ]
    for sub_path, sub_sha in submodules:
        commit_lines.append(f"submodule {sub_path}: {sub_sha}")
    commit_bytes = ("\n".join(commit_lines) + "\n").encode("ascii")

    seen: set[str] = set()
    file_count = 0
    with tarfile.open(out, mode="w:gz") as dst:
        file_count += _copy_tar_bytes_into(
            main_tar, dst, seen, skip_forbidden=True, is_submodule=False
        )
        for sub_tar in sub_tars:
            file_count += _copy_tar_bytes_into(
                sub_tar, dst, seen, skip_forbidden=True, is_submodule=True
            )

        info = tarfile.TarInfo(name="COMMIT.txt")
        info.size = len(commit_bytes)
        info.mode = 0o644
        dst.addfile(info, io.BytesIO(commit_bytes))
        file_count += 1

    return file_count, out.stat().st_size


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
    gpu_index: int = 0,
) -> int:
    """Run a timed single-GPU dummy forward + backward pass (no DataParallel).

    Note: peak memory reported here is for the small dummy CNN only and does
    not represent the memory footprint of CO3Net or CCNet.
    """
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        print("[error] benchmark requires a CUDA GPU")
        return 1

    gpu_count = torch.cuda.device_count()
    if not (0 <= gpu_index < gpu_count):
        print(f"[error] --gpu {gpu_index} out of range (visible GPUs: {gpu_count})")
        return 1

    device = torch.device(f"cuda:{gpu_index}")
    model = build_dummy_model(in_channels=channels, num_classes=num_classes).to(device)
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
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        _step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / max(steps, 1)) * 1000.0
    imgs_per_sec = (batch_size * steps) / max(elapsed, 1e-9)
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024**2)

    print(
        f"bench (dummy CNN, single GPU): gpu={gpu_index} batch={batch_size} "
        f"shape=({channels},{image_size},{image_size}) amp={use_amp} | "
        f"{ms_per_step:.2f} ms/step ({imgs_per_sec:.0f} img/s)"
    )
    print(
        f"gpu {gpu_index} peak memory (dummy CNN only): allocated={peak_alloc_mb:.1f} MiB "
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
        help="git repository root to pack (default: parent of scripts/)",
    )
    ap.add_argument(
        "--ref",
        default="HEAD",
        help="git ref/commit to pack with `git archive` (default: HEAD)",
    )
    ap.add_argument(
        "--include-third-party",
        action="store_true",
        help="also bundle third_party/ submodules at their pinned commits and patches",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write code-only .tar.gz archive from --ref to this path",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="print torch/CUDA versions and run a smoke test on every GPU",
    )
    ap.add_argument(
        "--bench",
        action="store_true",
        help="run a single-GPU dummy CNN forward + backward benchmark",
    )
    ap.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device index for --bench (one GPU per process; default: 0)",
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
        count, size = pack_repo(
            args.repo_root,
            args.out,
            ref=args.ref,
            include_third_party=args.include_third_party,
        )
        print(
            f"packed {count} files from {args.ref} "
            f"(third_party={'yes' if args.include_third_party else 'no'}) "
            f"-> {args.out} ({size / 1024:.1f} KiB)"
        )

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
            gpu_index=args.gpu,
        )
        exit_code = max(exit_code, rc)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
