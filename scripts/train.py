"""Train CO3Net or CCNet (our re-implementation).

    python scripts/train.py --config configs/co3net_tongji.yaml
"""

from __future__ import annotations

import argparse
import json

from palmrec.utils import load_config, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="override the seed in the config")
    args = ap.parse_args()

    cfg = load_config(args.config, {"seed": args.seed} if args.seed is not None else None)
    set_seed(cfg["seed"], cfg.get("deterministic", True))
    print(json.dumps(cfg, indent=2))

    # TODO(owner): build dataset/dataloader (palmrec.data), model
    # (palmrec.models.build_model), losses (palmrec.losses), optimizer
    # (Adam, lr / StepLR as in config), training loop, checkpointing to
    # cfg["checkpoint_dir"], and score dumping for scripts/evaluate.py.
    raise NotImplementedError("training loop not implemented yet")


if __name__ == "__main__":
    main()
