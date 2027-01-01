"""CPU-only unit tests for scripts/kaggle_pack.py (F-21)."""

from __future__ import annotations

import importlib.util
import tarfile
from pathlib import Path

import torch

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_pack.py"


def _load_kaggle_pack():
    spec = importlib.util.spec_from_file_location("kaggle_pack", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pack_repo_includes_code_and_excludes_sensitive_files(tmp_path: Path) -> None:
    kp = _load_kaggle_pack()

    repo = tmp_path / "repo"
    # Expected inclusions
    (repo / "src" / "palmrec").mkdir(parents=True)
    (repo / "src" / "palmrec" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "configs").mkdir()
    (repo / "configs" / "co3net_tongji.yaml").write_text("seed: 42\n", encoding="utf-8")
    (repo / "splits" / "tongji").mkdir(parents=True)
    (repo / "splits" / "tongji" / "train.txt").write_text("a.bmp 0 0\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "train.py").write_text("pass\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='palmrec'\n", encoding="utf-8")
    (repo / "requirements-lock-kaggle.txt").write_text("torch==2.7.1+cu128\n", encoding="utf-8")

    # Forbidden files that must never enter the archive
    (repo / "data" / "tongji").mkdir(parents=True)
    (repo / "data" / "tongji" / "0001.bmp").write_bytes(b"BM")
    (repo / "checkpoints").mkdir()
    (repo / "checkpoints" / "best.pt").write_bytes(b"weights")
    (repo / "results").mkdir()
    (repo / "results" / "metrics.json").write_text("{}", encoding="utf-8")
    (repo / "third_party" / "CO3Net").mkdir(parents=True)
    (repo / "third_party" / "CO3Net" / "train.py").write_text("pass\n", encoding="utf-8")
    (repo / "src" / "palmrec" / "__pycache__").mkdir()
    (repo / "src" / "palmrec" / "__pycache__" / "x.cpython-310.pyc").write_bytes(b"\x00")
    (repo / "scripts" / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "scripts" / "leak.bmp").write_bytes(b"BM")
    (repo / "scripts" / "leak.pth").write_bytes(b"weights")

    archive = tmp_path / "out" / "palmrec-code.tar.gz"
    count, size = kp.pack_repo(repo, archive)

    assert archive.is_file()
    assert size > 0

    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())

    expected = {
        "src/palmrec/__init__.py",
        "configs/co3net_tongji.yaml",
        "splits/tongji/train.txt",
        "scripts/train.py",
        "pyproject.toml",
        "requirements-lock-kaggle.txt",
    }
    assert count == len(expected)
    assert names == expected


def test_dummy_model_forward_backward_cpu() -> None:
    kp = _load_kaggle_pack()

    model = kp.build_dummy_model(in_channels=1, num_classes=16)
    x = torch.randn(4, 1, 128, 128)
    y = torch.randint(0, 16, (4,))

    logits = model(x)
    assert logits.shape == (4, 16)

    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
