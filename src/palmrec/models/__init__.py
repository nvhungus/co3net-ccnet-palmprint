"""Model zoo and shared interface contract for CO3Net and CCNet (S2-10).

Import and instantiate a model with ``build_model(cfg["model"])``.

Both ``CO3Net`` (``co3net.py``) and ``CCNet`` (``ccnet.py``) share the data
loader, losses, training loop, and evaluation pipeline. Every model registered
in ``build_model`` MUST follow the contract below.

Input tensor
------------
* Shape: ``(B, 1, 128, 128)`` (``in_channels=1``, 128 x 128 palm ROI).
* Dtype: ``torch.float32``.
* Normalization: grayscale ROI normalized per image over foreground pixels
  (``pixel > 0``) to zero mean and unit std with ``eps=1e-6`` (``NormSingleROI``
  in the official ``models/dataset.py``); zero background pixels remain ``0.0``.

Forward signature and return values
-----------------------------------
``forward(self, x: torch.Tensor, labels: torch.Tensor | None = None)``
``-> tuple[torch.Tensor, torch.Tensor]``

Returns ``(logits, supcon_features)``:

* ``logits``: ``torch.float32`` tensor of shape ``(B, num_classes)``.
  * In training mode (``self.training is True``): ``labels`` (shape ``(B,)``,
    ``torch.long``, values in ``[0, num_classes)``) MUST be provided. Computed
    by ``ArcMarginProduct(embedding_dim, num_classes, s=margin_scale, m=margin,
    easy_margin=easy_margin)`` after ``Dropout(p=dropout)``.
  * In evaluation mode (``self.training is False``): ``labels`` may be ``None``;
    returns ``margin_scale * cosine`` without the angular margin.
* ``supcon_features``: ``torch.float32`` tensor of shape
  ``(B, fc_hidden_dim + embedding_dim)`` (default ``(B, 6144)`` = ``4096 + 2048``),
  L2-normalized along the last dimension (``F.normalize(cat([h1, h2], 1), dim=-1)``),
  matching note (f) of ``docs/code_paper_mapping.md``.

Matching embedding
------------------
``extract_embedding(self, x: torch.Tensor) -> torch.Tensor``

* Equivalent to ``getFeatureCode(x)`` in the official repositories.
* Runs without ``Dropout`` or the classification head and returns the
  L2-normalized ``embedding_dim``-d vector (default ``(B, 2048)``, ``float32``,
  unit L2 norm) used by ``palmrec.matching`` for ``arccos(cos) / pi`` distance.
* Note: matching ALWAYS uses the 2048-d embedding, never the 6144-d
  ``supcon_features``.

Interface with ``palmrec.losses`` (from S2-08 / #9)
---------------------------------------------------
* Classification loss: ``nn.CrossEntropyLoss()(logits_v1, labels)`` where
  ``logits_v1`` has shape ``(B, num_classes)`` (view 1 only, matching official
  ``train.py`` L265) and ``labels`` has shape ``(B,)`` (``torch.long``).
* Supervised contrastive loss: ``SupConLoss(temperature)(features, labels)``
  where ``features = torch.stack([fe1, fe2], dim=1)`` has shape
  ``(B, 2, 6144)`` (already L2-normalized) and ``labels`` has shape ``(B,)``.
* Total loss: ``ce_weight * ce_loss + supcon_weight * supcon_loss``
  (default ``0.8 : 0.2``, ``temperature=0.07``).

Config keys under ``model:``
----------------------------
``build_model(model_cfg)`` pops/reads ``arch`` and forwards every remaining key
as keyword arguments to ``CO3Net(**kwargs)`` or ``CCNet(**kwargs)``.

Shared keys (both architectures):
* ``arch`` (``str``, required): ``"co3net"`` or ``"ccnet"``.
* ``num_classes`` (``int``, required): number of training palm identities
  (e.g. ``600`` for Tongji closed-set, or train-split identity count for open-set).
* ``in_channels`` (``int``, default ``1``): input image channels.
* ``fc_hidden_dim`` (``int``, default ``4096``): first FC layer width.
* ``embedding_dim`` (``int``, default ``2048``): second FC / matching embedding dim.
* ``dropout`` (``float``, default ``0.5``): dropout probability before ArcMargin.
* ``margin_scale`` (``float``, default ``30.0``): ArcMargin scale ``s``.
* ``margin`` (``float``, default ``0.5``): ArcMargin angular margin ``m``.
* ``easy_margin`` (``bool``, default ``False``): ArcMargin ``easy_margin`` flag.
* ``zero_mean_gabor`` (``bool``, default ``True``): zero-DC Gabor kernel (note (c)).
* ``learn_theta`` (``bool``, default ``False``): learn Gabor orientations (note (b)).
* ``learn_psi`` (``bool``, default ``False``): learn Gabor phase (note (b)).

CCNet-only key:
* ``com_weight`` (``float``, default ``0.8``): weight of channel competition vs.
  spatial competition in the comprehensive competition block.

Checkpoint format
-----------------
Saved by ``scripts/train.py`` under ``cfg["checkpoint_dir"]`` (git-ignored) via
``torch.save(payload, path)`` with keys::

    {
        "epoch": int,                  # 0-based epoch index
        "model_state_dict": dict,      # model.state_dict()
        "optimizer_state_dict": dict,  # optimizer.state_dict()
        "scheduler_state_dict": dict,  # scheduler.state_dict()
        "config": dict,                # resolved YAML config
        "seed": int,                   # run seed
        "val_eer": float | None,       # validation EER (for best selection)
    }

Standard filenames: ``best.pt`` (lowest ``val_eer``), ``last.pt`` (latest
epoch), and periodic ``epoch_<E>.pt`` every ``train.save_interval`` epochs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a palmprint model from the ``model:`` section of a config."""
    arch = model_cfg["arch"]
    kwargs = {k: v for k, v in model_cfg.items() if k != "arch"}
    if arch == "co3net":
        from .co3net import CO3Net

        return CO3Net(**kwargs)
    if arch == "ccnet":
        from .ccnet import CCNet

        return CCNet(**kwargs)
    raise ValueError(f"unknown arch: {arch}")
