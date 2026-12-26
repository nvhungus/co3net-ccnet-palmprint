"""Palm ROI extraction for 11K Hands (task F-18).

11K Hands only provides full-hand photos (1600 x 1200 RGB, hand on a white
background, wrist entering from one image border, fingers often closed). The
CO3Net / CCNet networks expect a Tongji-like palm ROI (128 x 128 grayscale,
finger side at the top), so each palmar photo is turned into one ROI:

1. **Hand mask** on a 4x down-scaled copy: "distance from white"
   ``1 - min(R, G, B)`` thresholded with Otsu, computed only on pixels that
   are not very dark so that dark sleeves do not pull the threshold up
   (clamped to ``[min_threshold, max_threshold]``); pixels that cannot be
   skin are removed (dark and grey, or a hue outside red-yellow: sleeves,
   watches, rings); then opening, largest connected component, closing,
   hole filling.
2. **Palm centre and size**: the centre of the largest inscribed circle of
   the mask (maximum of the Euclidean distance transform, image borders count
   as background) and its radius ``R``. This does not need separated fingers,
   unlike the classic finger-valley method.
3. **Hand axis**: the wrist point is the centre of the longest contiguous
   run of hand / arm / sleeve pixels along the image border, walked as one
   loop (an arm may enter through a corner; fingertips touching a border give
   shorter runs). In 11K Hands the arm always enters from the **top** border
   (possibly through a top corner), so the run must touch the top border
   (``wrist_border``); otherwise, e.g. when only the fingertips touch the
   bottom border, the image is rejected instead of guessing the direction.
   The first axis goes from the wrist through the palm centre.
   The final axis is the mean direction of the mask pixels farther than
   ``finger_min_r * R`` inside a cone of ``finger_cone_deg`` around it (the
   fingers, closed or not; the thumb is mostly outside the cone). No finger
   pixels in the cone (e.g. a hand cut by the image border) -> failure.
4. **ROI square**: side ``side * R``, centre moved by ``shift * R`` towards
   the fingers and by ``lateral * R`` away from the thumb (the thumb side is
   known from the hand label), rotated so the fingers point up, sampled from
   the full-resolution grayscale image and resized to ``out_size``
   (anti-aliased).
5. **Orientation**: 11K left and right palms are mirror images of each
   other; Tongji ROIs look like 11K *left* palms, so *right* palms are flipped
   horizontally (``mirror=True``). Measured, see ``splits/README.md``.

``side``, ``shift`` and ``lateral`` were chosen on random samples of the
palmar images (see ``data/README.md``): ``lateral`` moves the square off the
thenar crease (dark band on the thumb side of the mean ROI); ``shift`` puts
the top edge at ``0.7 R`` above the palm centre, the highest position at
which finger gaps and rings almost never enter the square (they did in about
1 ROI in 5 with the top edge at ``0.95 R``); ``side`` is the largest square
that then stays inside the hand mask.
Images that fail a check raise :class:`RoiError`; they are reported as
failure-to-enrol (FTE) and removed from the split lists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu
from skimage.transform import warp


class RoiError(ValueError):
    """The ROI of an image cannot be extracted reliably (counted as FTE)."""


@dataclass(frozen=True)
class RoiParams:
    work_scale: int = 4  # mask computed on a (W / 4) x (H / 4) copy
    min_threshold: float = 0.08  # bounds of the Otsu threshold on 1 - min(RGB)
    max_threshold: float = 0.35
    otsu_max_dist: float = 0.6  # Otsu ignores darker pixels (sleeves, hair, shadows)
    skin_min_sat: float = 0.15  # below: grey; grey and darker than skin_min_value -> not skin
    skin_min_value: float = 0.5
    skin_hue_deg: tuple[float, float] = (330.0, 70.0)  # red ... yellow, wraps around 0
    min_area: float = 0.05  # hand mask area, fraction of the image
    max_area: float = 0.80
    min_radius: float = 0.08  # inscribed radius, fraction of min(H, W)
    finger_min_r: float = 1.4  # finger pixels: farther than 1.4 R from the centre ...
    finger_cone_deg: float = 50.0  # ... and within +-50 deg of the wrist->palm axis
    min_finger_px: int = 50  # fewer finger pixels in the cone -> failure (FTE)
    wrist_border: str | None = "top"  # the wrist run must touch this border (None: any)
    side: float = 1.1  # ROI side, in units of R
    shift: float = 0.15  # ROI centre shift towards the fingers, in units of R
    lateral: float = 0.2  # ROI centre shift away from the thumb, in units of R
    min_inside: float = 0.97  # fraction of the ROI square that must lie on the hand
    out_size: int = 128


DEFAULT_PARAMS = RoiParams()


@dataclass(frozen=True)
class PalmGeometry:
    """Palm geometry in full-resolution pixel coordinates (x right, y down)."""

    center: tuple[float, float]
    radius: float
    axis: tuple[float, float]  # unit vector from the palm centre towards the fingers
    wrist_side: str  # border with most wrist pixels: top / bottom / left / right
    finger_px: int  # mask pixels used to estimate the finger direction
    inside: float  # fraction of the ROI square on the hand mask
    threshold: float  # Otsu threshold used for the mask

    def as_dict(self) -> dict:
        d = asdict(self)
        d["angle_deg"] = float(np.degrees(np.arctan2(self.axis[1], self.axis[0])))
        return d


def hand_mask(
    rgb_small: np.ndarray, params: RoiParams = DEFAULT_PARAMS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Masks of a small RGB image (uint8 or float in [0, 1]).

    Returns ``(hand, body, threshold)``: ``hand`` = skin pixels of the hand
    (used for the palm geometry), ``body`` = everything that is not white
    background and is connected to the hand, sleeves and watches included
    (used to find where the arm enters the image).
    """
    a = rgb_small.astype(np.float32)
    if a.max() > 1.0:
        a /= 255.0
    whiteness_dist = 1.0 - a.min(axis=2)
    if np.ptp(whiteness_dist) < 1e-6:
        raise RoiError("no hand: uniform image")
    usable = whiteness_dist[whiteness_dist < params.otsu_max_dist]
    if usable.size == 0 or np.ptp(usable) < 1e-6:
        raise RoiError("no hand: no light background")
    t = float(np.clip(threshold_otsu(usable), params.min_threshold, params.max_threshold))

    hsv = rgb2hsv(a)
    hue, sat, value = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
    lo, hi = params.skin_hue_deg
    skin_hue = (hue >= lo) | (hue <= hi) if lo > hi else (hue >= lo) & (hue <= hi)
    grey_dark = (sat < params.skin_min_sat) & (value < params.skin_min_value)
    not_skin = grey_dark | ((sat >= params.skin_min_sat) & ~skin_hue)

    foreground = whiteness_dist > t
    m = _morph(ndi.binary_opening, foreground & ~not_skin, 2)
    lab, n = ndi.label(m)
    if n == 0:
        raise RoiError("no hand: empty mask")
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_fill_holes(_morph(ndi.binary_closing, m, 3))

    body_lab, _ = ndi.label(_morph(ndi.binary_closing, foreground | m, 3))
    body = body_lab == np.bincount(body_lab[m]).argmax()
    return m, body, t


def _wrist_point(body: np.ndarray, required: str | None = None) -> tuple[np.ndarray, str]:
    """Centre of the longest contiguous run of ``body`` pixels along the image border.

    The border is walked as one closed loop, so an arm entering through a
    corner gives a single run; fingertips touching another border give
    shorter runs and are ignored. With ``required`` (e.g. ``"top"``), only
    runs touching that border are considered.
    """
    h, w = body.shape
    loop = (
        [(x, 0, "top") for x in range(w)]
        + [(w - 1, y, "right") for y in range(1, h)]
        + [(x, h - 1, "bottom") for x in range(w - 2, -1, -1)]
        + [(0, y, "left") for y in range(h - 2, 0, -1)]
    )
    on = np.array([body[y, x] for x, y, _ in loop])
    if not on.any():
        raise RoiError("hand does not touch the image border (wrist not found)")
    if on.all():
        raise RoiError("hand covers the whole image border")
    start = int(np.argmin(on))  # begin the walk on a background pixel
    order = [(start + i) % len(loop) for i in range(len(loop))]
    best: list[int] = []
    run: list[int] = []
    for i in order + [start]:
        if on[i]:
            run.append(i)
        else:
            ok = required is None or any(loop[j][2] == required for j in run)
            if ok and len(run) > len(best):
                best = run
            run = []
    if not best:
        raise RoiError(f"wrist not on the {required} border")
    pts = np.array([loop[i][:2] for i in best], dtype=np.float64)
    side = max(("top", "right", "bottom", "left"), key=[loop[i][2] for i in best].count)
    return pts.mean(axis=0), side


def _morph(op, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Binary opening / closing that keeps a hand touching the image border.

    SciPy treats pixels outside the image as background, so an erosion would
    cut the wrist off the border; padding by edge replication avoids that.
    """
    k = iterations
    padded = np.pad(mask, k, mode="edge")
    return op(padded, iterations=iterations)[k:-k, k:-k]


def _roi_frame(center, radius, axis, mirror: bool, params: RoiParams):
    """Centre, side, axis and normal (x, y) of the ROI square.

    Before mirroring, the thumb is on the ``-n`` side for left palms and on
    the ``+n`` side for right palms (``mirror=True``).
    """
    u = np.asarray(axis, dtype=np.float64)
    n = np.array([-u[1], u[0]])  # image-right of the ROI when the fingers point up
    away_from_thumb = -n if mirror else n
    c = (
        np.asarray(center, dtype=np.float64)
        + params.shift * radius * u
        + params.lateral * radius * away_from_thumb
    )
    return c, params.side * radius, u, n


def _square_map(c, side, u, n, size):
    """Inverse map for ``skimage.transform.warp``: output (col, row) -> input (x, y)."""

    def inv(coords):
        s = (coords + 0.5) / size - 0.5  # in [-0.5, 0.5]; row 0 = finger side
        return c[None] + s[:, :1] * side * n[None] - s[:, 1:2] * side * u[None]

    return inv


def palm_geometry(
    mask: np.ndarray,
    scale: float,
    params: RoiParams = DEFAULT_PARAMS,
    body: np.ndarray | None = None,
    mirror: bool = False,
) -> PalmGeometry:
    """Palm centre, radius and axis from a hand mask computed at 1 / ``scale``.

    ``body`` (hand + arm + sleeve, see :func:`hand_mask`) locates the wrist;
    the hand mask itself is used when it is not given. ``mirror`` = right
    palm (decides on which side the thumb is, for the ROI check).
    """
    h, w = mask.shape
    area = mask.mean()
    if not params.min_area <= area <= params.max_area:
        raise RoiError(f"hand mask area {area:.2f} outside [{params.min_area}, {params.max_area}]")

    dist = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    radius = float(dist[cy, cx])
    if radius < params.min_radius * min(h, w):
        raise RoiError(f"palm too small (inscribed radius {radius:.1f} px at 1/{scale:g})")

    wrist, wrist_side = _wrist_point(mask if body is None else body, params.wrist_border)

    center = np.array([cx, cy], dtype=np.float64)
    u = center - wrist
    if np.linalg.norm(u) < 1e-6:
        raise RoiError("palm centre on the wrist border")
    u /= np.linalg.norm(u)

    yy, xx = np.nonzero(mask)
    vx, vy = xx - cx, yy - cy
    rr = np.hypot(vx, vy)
    cos_to_axis = (vx * u[0] + vy * u[1]) / np.maximum(rr, 1e-9)
    fingers = (rr > params.finger_min_r * radius) & (
        cos_to_axis > np.cos(np.radians(params.finger_cone_deg))
    )
    finger_px = int(fingers.sum())
    if finger_px < params.min_finger_px:
        raise RoiError(f"fingers not found ({finger_px} px in the cone)")
    f = np.array([vx[fingers].mean(), vy[fingers].mean()])
    u = f / np.linalg.norm(f)

    c, side, u_, n = _roi_frame(center, radius, u, mirror, params)
    probe = warp(
        mask.astype(np.float64),
        _square_map(c, side, u_, n, 32),
        output_shape=(32, 32),
        order=0,
        mode="constant",
        cval=0.0,
    )
    inside = float(probe.mean())
    if inside < params.min_inside:
        raise RoiError(f"ROI leaves the hand ({inside:.0%} of the square on the hand)")

    def to_full(p: float) -> float:  # pixel centres: small (p) -> full resolution
        return float((p + 0.5) * scale - 0.5)

    return PalmGeometry(
        center=(to_full(cx), to_full(cy)),
        radius=radius * scale,
        axis=(float(u[0]), float(u[1])),
        wrist_side=wrist_side,
        finger_px=finger_px,
        inside=inside,
        threshold=0.0,
    )


def crop_roi(
    gray: np.ndarray, geom: PalmGeometry, mirror: bool, params: RoiParams = DEFAULT_PARAMS
) -> np.ndarray:
    """Cut the rotated ROI square from a full-resolution grayscale image (uint8 out)."""
    c, side, u, n = _roi_frame(geom.center, geom.radius, geom.axis, mirror, params)
    big = max(params.out_size, int(np.ceil(side)))  # sample at native resolution first
    patch = warp(
        gray.astype(np.float64),
        _square_map(c, side, u, n, big),
        output_shape=(big, big),
        order=1,
        mode="edge",
        preserve_range=True,
    )
    patch = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    roi = np.asarray(
        Image.fromarray(patch).resize((params.out_size, params.out_size), Image.LANCZOS)
    )
    return np.ascontiguousarray(roi[:, ::-1]) if mirror else roi


def extract_roi(
    image: Image.Image, mirror: bool, params: RoiParams = DEFAULT_PARAMS
) -> tuple[np.ndarray, PalmGeometry]:
    """Full pipeline for one 11K Hands photo. Raises :class:`RoiError` on failure."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    small = rgb.resize(
        (max(1, w // params.work_scale), max(1, h // params.work_scale)), Image.BILINEAR
    )
    mask, body, t = hand_mask(np.asarray(small), params)
    geom = palm_geometry(mask, w / small.size[0], params, body=body, mirror=mirror)
    geom = PalmGeometry(**{**asdict(geom), "threshold": t})
    gray = np.asarray(rgb.convert("L"))
    return crop_roi(gray, geom, mirror, params), geom
