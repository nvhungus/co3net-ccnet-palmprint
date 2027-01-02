"""CPU-only unit tests for scripts/kaggle_pack.py (F-21)."""

from __future__ import annotations

import importlib.util
import subprocess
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


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")


def test_pack_repo_archives_commit_only_and_writes_commit_txt(tmp_path: Path) -> None:
    kp = _load_kaggle_pack()

    repo = tmp_path / "repo"
    _init_git_repo(repo)

    # Committed files
    (repo / "src" / "palmrec").mkdir(parents=True)
    (repo / "src" / "palmrec" / "__init__.py").write_text("V = 1\n", encoding="utf-8")
    (repo / "configs").mkdir()
    (repo / "configs" / "co3net_tongji.yaml").write_text("seed: 42\n", encoding="utf-8")
    (repo / "splits" / "tongji").mkdir(parents=True)
    (repo / "splits" / "tongji" / "train.txt").write_text("a.bmp 0 0\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "train.py").write_text("pass\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='palmrec'\n", encoding="utf-8")
    (repo / "requirements-lock-kaggle.txt").write_text("torch==2.11.0+cu130\n", encoding="utf-8")
    (repo / "third_party" / "patches").mkdir(parents=True)
    (repo / "third_party" / "patches" / "demo.patch").write_text("diff\n", encoding="utf-8")

    # Committed forbidden files (must still be filtered out)
    (repo / "data" / "tongji").mkdir(parents=True)
    (repo / "data" / "tongji" / "0001.bmp").write_bytes(b"BM")

    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial commit")
    head_sha = _git(repo, "rev-parse", "HEAD")

    # Dirty working-tree edits & untracked files (must NEVER be packed)
    (repo / "src" / "palmrec" / "__init__.py").write_text("V = 999\n", encoding="utf-8")
    (repo / "src" / "palmrec" / "untracked.py").write_text("secret\n", encoding="utf-8")
    (repo / "scripts" / ".env").write_text("TOKEN=123\n", encoding="utf-8")
    (repo / "checkpoints").mkdir()
    (repo / "checkpoints" / "best.pt").write_bytes(b"weights")

    archive = tmp_path / "out" / "palmrec-code.tar.gz"
    count, size = kp.pack_repo(repo, archive, ref="HEAD", include_third_party=False)

    assert archive.is_file()
    assert size > 0

    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
        init_src = tar.extractfile("src/palmrec/__init__.py").read().decode("utf-8")
        commit_txt = tar.extractfile("COMMIT.txt").read().decode("ascii")

    expected = {
        "src/palmrec/__init__.py",
        "configs/co3net_tongji.yaml",
        "splits/tongji/train.txt",
        "scripts/train.py",
        "pyproject.toml",
        "requirements-lock-kaggle.txt",
        "COMMIT.txt",
    }
    assert count == len(expected)
    assert names == expected
    assert init_src.strip() == "V = 1"  # committed version, not dirty working tree
    assert f"commit: {head_sha}" in commit_txt
    assert "date: " in commit_txt
    assert "in_origin_main: no" in commit_txt


def test_pack_repo_include_third_party_keeps_submodule_data_txt_and_filters_images(
    tmp_path: Path,
) -> None:
    kp = _load_kaggle_pack()

    # Create a fake upstream CCNet submodule containing data/train_Tongji.txt and an image
    sub_src = tmp_path / "ccnet_upstream"
    _init_git_repo(sub_src)
    (sub_src / "data").mkdir()
    (sub_src / "data" / "train_Tongji.txt").write_text("img.bmp 0\n", encoding="utf-8")
    (sub_src / "data" / "leak.bmp").write_bytes(b"BM")
    (sub_src / "train.py").write_text("pass\n", encoding="utf-8")
    _git(sub_src, "add", "-A")
    _git(sub_src, "commit", "-m", "upstream ccnet")
    sub_sha = _git(sub_src, "rev-parse", "HEAD")

    # Create main repo with third_party/CCNet added as a git submodule
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    (repo / "pyproject.toml").write_text("[project]\nname='palmrec'\n", encoding="utf-8")
    (repo / "third_party" / "patches").mkdir(parents=True)
    (repo / "third_party" / "patches" / "ccnet.patch").write_text("diff\n", encoding="utf-8")
    _git(
        repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        str(sub_src),
        "third_party/CCNet",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add patch and submodule")

    archive = tmp_path / "out" / "with_tp.tar.gz"
    kp.pack_repo(repo, archive, ref="HEAD", include_third_party=True)

    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
        commit_txt = tar.extractfile("COMMIT.txt").read().decode("ascii")

    assert "third_party/patches/ccnet.patch" in names
    assert "third_party/CCNet/train.py" in names
    assert "third_party/CCNet/data/train_Tongji.txt" in names
    assert "third_party/CCNet/data/leak.bmp" not in names
    assert "include_third_party: yes" in commit_txt
    assert f"submodule third_party/CCNet: {sub_sha}" in commit_txt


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
