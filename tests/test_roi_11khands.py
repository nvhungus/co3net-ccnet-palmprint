"""Tests for the 11K Hands ROI extraction on synthetic hand photos.

The synthetic hand mimics an 11K Hands palmar photo: white background, the
arm entering from the top border, a round palm (so the largest inscribed
circle is unique), four fingers pointing away
from the wrist and a thumb on one side. Shapes are drawn in "hand
coordinates" (palm centre at the origin, fingers towards +y) and then
rotated, so the expected palm centre and axis are known exactly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from palmrec.data.roi_11khands import (
    DEFAULT_PARAMS,
    RoiError,
    _roi_frame,
    crop_roi,
    extract_roi,
)

W, H = 800, 600
CENTER = np.array([400.0, 300.0])
SKIN = (222, 172, 140)
CREASE = (170, 120, 95)
SLEEVE = (60, 60, 65)


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def synthetic_hand(
    angle_deg: float = 0.0,
    thumb_side: int = 1,
    arm: str = "top",
    sleeve: bool = False,
) -> Image.Image:
    """RGB photo of a synthetic palm. ``arm`` = "top", "bottom" or "none".

    ``thumb_side`` = +1 puts the thumb at hand-x > 0, i.e. image-right when
    the fingers point down: the ``-n`` side of the ROI frame, where 11K Hands
    *left* palms have their thumb. -1 puts it on the other side.
    """
    th = np.radians(angle_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    flip = arm == "bottom"  # wrist at the bottom: fingers point up

    def to_img(pts):
        out = []
        for x, y in pts:
            v = np.array([x, -y if flip else y], dtype=np.float64)
            p = CENTER + rot @ v
            out.append((float(p[0]), float(p[1])))
        return out

    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    if arm != "none":
        d.polygon(to_img(_rect(-60, -900, 60, -100)), fill=SKIN)  # long arm, crosses the border
        if sleeve:
            d.polygon(to_img(_rect(-70, -900, 70, -230)), fill=SLEEVE)
    cx, cy = to_img([(0, 0)])[0]
    d.ellipse([cx - 120, cy - 120, cx + 120, cy + 120], fill=SKIN)  # palm, R = 120
    for fx in (-90, -30, 30, 90):  # fingers, gaps wide enough to survive the closing
        d.polygon(to_img(_rect(fx - 12, 60, fx + 12, 255)), fill=SKIN)
    tx = thumb_side * 150
    d.polygon(to_img(_rect(tx - 40, 20, tx + 40, 70)), fill=SKIN)  # thumb, outside the cone
    for a, b in (((-100, -40), (90, 60)), ((-100, 20), (60, -90)), ((-60, 100), (40, -100))):
        d.line(to_img([a, b]), fill=CREASE, width=5)  # palm "lines" (non-symmetric texture)
    return img


def _expected_axis_deg(angle_deg: float) -> float:
    # hand +y (fingers) rotated by angle: (-sin, cos) -> angle 90 + angle_deg
    return 90.0 + angle_deg


@pytest.mark.parametrize("angle", [0.0, 25.0, -30.0])
def test_extract_finds_centre_radius_and_axis(angle):
    roi, geom = extract_roi(synthetic_hand(angle), mirror=False)
    assert roi.shape == (DEFAULT_PARAMS.out_size, DEFAULT_PARAMS.out_size)
    assert roi.dtype == np.uint8
    assert np.hypot(*(np.array(geom.center) - CENTER)) < 20
    assert 100 < geom.radius < 140  # inscribed circle of the round palm, R = 120
    assert abs(geom.as_dict()["angle_deg"] - _expected_axis_deg(angle)) < 6
    assert geom.wrist_side == "top"
    assert geom.inside >= DEFAULT_PARAMS.min_inside


def test_roi_is_on_the_palm():
    roi, _ = extract_roi(synthetic_hand(), mirror=False)
    gray_skin = np.asarray(Image.new("RGB", (1, 1), SKIN).convert("L"))[0, 0]
    assert roi.max() < gray_skin + 15  # no white background (only Lanczos ringing)
    assert roi.min() < gray_skin - 20  # the drawn palm lines are visible


def test_dark_sleeve_does_not_break_the_mask():
    _, geom = extract_roi(synthetic_hand(10.0, sleeve=True), mirror=False)
    assert np.hypot(*(np.array(geom.center) - CENTER)) < 20
    assert abs(geom.as_dict()["angle_deg"] - _expected_axis_deg(10.0)) < 6
    assert geom.wrist_side == "top"


def test_mirror_is_a_horizontal_flip_without_lateral_shift():
    params = replace(DEFAULT_PARAMS, lateral=0.0)
    img = synthetic_hand(15.0)
    _, geom = extract_roi(img, mirror=False, params=params)
    gray = np.asarray(img.convert("L"))
    left = crop_roi(gray, geom, mirror=False, params=params)
    right = crop_roi(gray, geom, mirror=True, params=params)
    np.testing.assert_array_equal(right, left[:, ::-1])


def test_lateral_shift_is_symmetric_between_hands():
    center, radius, axis = (400.0, 300.0), 100.0, (0.0, 1.0)
    base, *_ = _roi_frame(center, radius, axis, False, replace(DEFAULT_PARAMS, lateral=0.0))
    c_left, *_ = _roi_frame(center, radius, axis, False, DEFAULT_PARAMS)
    c_right, *_ = _roi_frame(center, radius, axis, True, DEFAULT_PARAMS)
    np.testing.assert_allclose(c_left - base, -(c_right - base))
    np.testing.assert_allclose(np.linalg.norm(c_left - base), DEFAULT_PARAMS.lateral * radius)
    # left palm: thumb on -n, so the square moves to +n = (-u_y, u_x) = (-1, 0)
    assert c_left[0] < base[0]


def test_lateral_shift_moves_away_from_the_drawn_thumb():
    """Left palm (mirror=False) with its thumb on the -n side, as measured in 11K Hands."""
    _, geom = extract_roi(synthetic_hand(thumb_side=1), mirror=False)
    u = np.array(geom.axis)
    n = np.array([-u[1], u[0]])
    thumb_img = CENTER + np.array([150.0, 45.0])  # thumb_side=+1, angle 0: hand x -> image x
    base = np.array(geom.center)
    c, *_ = _roi_frame(geom.center, geom.radius, geom.axis, False, DEFAULT_PARAMS)
    assert np.dot(thumb_img - base, n) < 0  # the thumb is on the -n side ...
    assert np.dot(c - base - DEFAULT_PARAMS.shift * geom.radius * u, n) > 0  # ... square on +n


def test_blank_image_fails():
    with pytest.raises(RoiError, match="no hand"):
        extract_roi(Image.new("RGB", (W, H), (255, 255, 255)), mirror=False)


def test_floating_hand_fails():
    with pytest.raises(RoiError, match="does not touch the image border"):
        extract_roi(synthetic_hand(arm="none"), mirror=False)


def test_wrist_on_the_bottom_border_fails():
    with pytest.raises(RoiError, match="wrist not on the top border"):
        extract_roi(synthetic_hand(arm="bottom"), mirror=False)


def test_any_border_allowed_when_not_required():
    params = replace(DEFAULT_PARAMS, wrist_border=None)
    _, geom = extract_roi(synthetic_hand(arm="bottom"), mirror=False, params=params)
    assert geom.wrist_side == "bottom"
    assert abs(geom.as_dict()["angle_deg"] - (-90.0)) < 6  # fingers point up
