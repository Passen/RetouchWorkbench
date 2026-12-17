"""Independent projection fixtures for the automatic local developing pipeline."""
import cv2
import numpy as np
import pytest

from app.models import Recipe
from app.services.color_pipeline import apply_color_pipeline, measure_light, suggest_recipe
from app.services.geometry_portrait import apply_geometry


def tilted_grid(angle=2.2, horizontal=0.06, vertical=-0.1, size=(900, 600)):
    w, h = size
    board = np.full((h, w, 3), 169, np.uint8)
    for t in np.linspace(.1, .9, 6):
        cv2.line(board, (int(w*t), 30), (int(w*t), h-30), (75, 75, 75), 3, cv2.LINE_AA)
        cv2.line(board, (30, int(h*t)), (w-30, int(h*t)), (75, 75, 75), 3, cv2.LINE_AA)
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    shift = np.array([[1, 0, (w-1)/2], [0, 1, (h-1)/2], [0, 0, 1.]])
    rectify = np.array([[c, s, 0], [-s, c, 0], [horizontal/w, vertical/h, 1.]])
    proj = shift @ np.linalg.inv(rectify) @ np.linalg.inv(shift)
    return cv2.warpPerspective(board, proj, (w, h), borderValue=(169,)*3)


@pytest.mark.parametrize("roll,px,py,size", [
    (2.2, 6, -10, (900, 600)), (-1.3, -8, 7, (600, 900)), (0, 0, 12, (900, 600)),
    (3.5, 0, 0, (900, 600)), (0, 0, 0, (800, 800)),
])
def test_upright_recovers_two_axes_without_blank_edges(roll, px, py, size):
    from app.services.upright import estimate_upright
    image = tilted_grid(roll, px/100, py/100, size)
    correction = estimate_upright(image)
    assert correction.straighten == pytest.approx(roll, abs=.35)
    assert correction.perspective_x == pytest.approx(px, abs=1.25)
    assert correction.perspective_y == pytest.approx(py, abs=1.25)
    fixed = apply_geometry(image, Recipe(**vars(correction)))
    assert fixed.size > .73 * image.size and fixed.min() > 20
    # Independently inspect the rendered lines, not the recipe.
    lines = cv2.createLineSegmentDetector().detect(fixed[:, :, 0].copy())[0][:, 0]
    delta = lines[:, 2:] - lines[:, :2]
    err = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 45) % 90 - 45
    assert np.percentile(np.abs(err[np.linalg.norm(delta, axis=1) > 45]), 85) < .55


def test_upright_rejects_single_edge_and_protects_edge_faces():
    from app.services.upright import estimate_upright
    empty = np.zeros((500, 800, 3), np.uint8)
    cv2.line(empty, (10, 200), (780, 245), (255,)*3, 7)
    assert not any(vars(estimate_upright(empty)).values())
    image = tilted_grid(4, 0, 0)
    face = dict(x=.002, y=.025, w=.12, h=.18)
    assert abs(estimate_upright(image, [face]).straighten) < 1
    assert estimate_upright(image, [dict(face, is_background=True)]).straighten > 3.5


def test_auto_tone_opens_flat_range_without_clipping_or_tint():
    ramp = np.tile(np.linspace(48, 196, 256, dtype=np.uint8), (100, 1))
    img = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR)
    recipe = suggest_recipe(measure_light(img))
    result = apply_color_pipeline(img, recipe)
    assert recipe.whites > 0 and recipe.blacks < 0
    assert result[0, 0, 0] < 45 and result[0, -1, 0] > 202
    assert np.array_equal(result[..., 0], result[..., 2])
    assert np.min(np.diff(result[0, :, 0].astype(int))) >= 0


def test_auto_tone_protects_bright_screen_and_mixed_lighting():
    img = np.full((300, 600, 3), (24, 34, 54), np.uint8)
    img[:160] = np.linspace(212, 255, 600, dtype=np.uint8)[None, :, None]
    recipe = suggest_recipe(measure_light(img))
    out = apply_color_pipeline(img, recipe)
    assert recipe.whites < 0 and recipe.highlights < 0
    assert out[0, 250, 1] < img[0, 250, 1] and out[-1, 250, 1] > img[-1, 250, 1]
    assert len(np.unique(out[0, :, 1])) >= 40
    assert out[0, -1, 1] == 255
    img[:, :300] = (124, 135, 140)
    img[:, 300:] = (140, 135, 124)
    mixed = suggest_recipe(measure_light(img))
    assert mixed.warmth == mixed.tint == 0


def test_upright_matches_viewer_axes_after_quarter_turn():
    from app.services.geometry_portrait import rotate_quarter, transform_faces_for_turn
    from app.services.upright import estimate_upright

    # Create a portrait image with vertical keystone, then store it rotated 90° CCW so turn=1 makes it upright.
    upright_src = tilted_grid(angle=1.8, horizontal=0.0, vertical=0.11, size=(600, 900))
    sideways = cv2.rotate(upright_src, cv2.ROTATE_90_COUNTERCLOCKWISE)
    turned = rotate_quarter(sideways, 1)
    correction = estimate_upright(turned)
    assert correction.straighten == pytest.approx(1.8, abs=.4)
    assert correction.perspective_y == pytest.approx(11.0, abs=1.5)
    assert abs(correction.perspective_x) < 1.5

    # Rendering sideways with turn=1 + viewer-space correction must rectify all lines.
    fixed = apply_geometry(sideways, Recipe(turn=1, **vars(correction)))
    lines = cv2.createLineSegmentDetector().detect(fixed[:, :, 0].copy())[0][:, 0]
    delta = lines[:, 2:] - lines[:, :2]
    err = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) + 45) % 90 - 45
    assert np.percentile(np.abs(err[np.linalg.norm(delta, axis=1) > 45]), 85) < .65

    # Face boxes rotate consistently with quarter turns.
    rotated_faces = transform_faces_for_turn([{"x": 0.1, "y": 0.2, "w": 0.2, "h": 0.3}], 1)
    assert rotated_faces[0]["x"] == pytest.approx(0.5)
    assert rotated_faces[0]["y"] == pytest.approx(0.1)
    assert rotated_faces[0]["w"] == pytest.approx(0.3)
    assert rotated_faces[0]["h"] == pytest.approx(0.2)
