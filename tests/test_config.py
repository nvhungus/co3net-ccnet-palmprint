from pathlib import Path

from palmrec.utils import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_inheritance_and_substitution():
    cfg = load_config(CONFIGS / "ccnet_tongji.yaml")
    assert cfg["name"] == "ccnet_tongji"
    assert cfg["model"]["arch"] == "ccnet"
    assert cfg["train"]["batch_size"] == 1024          # from default.yaml
    assert cfg["output_dir"] == "results/ccnet_tongji"


def test_override():
    cfg = load_config(CONFIGS / "co3net_tongji.yaml", {"seed": 1, "train": {"epochs": 10}})
    assert cfg["seed"] == 1
    assert cfg["train"]["epochs"] == 10
    assert cfg["train"]["lr"] == 0.001
