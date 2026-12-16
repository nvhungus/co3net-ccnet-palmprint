"""Model zoo. Import a model with ``build_model(cfg["model"])``."""


def build_model(model_cfg: dict):
    arch = model_cfg["arch"]
    if arch == "co3net":
        from .co3net import CO3Net

        return CO3Net(**{k: v for k, v in model_cfg.items() if k != "arch"})
    if arch == "ccnet":
        from .ccnet import CCNet

        return CCNet(**{k: v for k, v in model_cfg.items() if k != "arch"})
    raise ValueError(f"unknown arch: {arch}")
