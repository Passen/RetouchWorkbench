import cv2
import numpy as np
import pytest

from app.models import Recipe
from app.services.color_pipeline import apply_color_pipeline, measure_light, suggest_recipe
from app.services.geometry_portrait import render_photo_recipe
from app.services.upright import Upright, estimate_upright, suggest_smart_crop
from test_develop import tilted_grid


def test_detail_bands_mask_and_overlap():
    y, x = np.indices((750, 1000))
    values = (120 + 16*np.sin(x*.63) + 23*np.sin(y*.13)).astype(np.uint8)
    img = cv2.cvtColor(values, cv2.COLOR_GRAY2BGR)
    for key in ("texture", "clarity"):
        up = apply_color_pipeline(img, Recipe(**{key: 65}))
        down = apply_color_pipeline(img, Recipe(**{key: -65}))
        assert up.std() > img.std() > down.std()
        assert np.array_equal(up[..., 0], up[..., 2])
        assert np.array_equal(up[240:640], apply_color_pipeline(img[180:700], Recipe(**{key: 65}))[60:460])
    grain = np.random.default_rng(30).integers(114,127,(150,340),dtype=np.uint8)
    grain[:, 170:] += 80
    sample = cv2.cvtColor(grain, cv2.COLOR_GRAY2BGR)
    unmasked = apply_color_pipeline(sample, Recipe(sharpness=100))
    masked = apply_color_pipeline(sample, Recipe(sharpness=100, sharpen_mask=100))
    assert masked[:, :125].std() < unmasked[:, :125].std()
    assert masked[:,170].mean() > sample[:,170].mean()
    assert Recipe.model_validate({}).sharpen_mask == 0
    with pytest.raises(ValueError):
        Recipe(texture=101)


def test_white_screen_face_and_neutral_walls():
    img = np.full((400,600,3), 252, np.uint8)
    f = dict(x=.2,y=.4,w=.16,h=.25)
    img[160:260,120:216] = (85,120,175)
    img[:110] = np.linspace(205,255,600,dtype=np.uint8)[None,:,None]
    recipe = suggest_recipe(measure_light(img,[f]))
    out = render_photo_recipe(img,recipe,[f])
    assert .45 <= recipe.exposure <= 1.15 and recipe.highlights <= -42
    assert 175 <= measure_light(out,[f]).face_median <= 205
    assert len(np.unique(out[20,:,0])) >= 35 and out[20,-1,0] == 255
    assert np.diff(out[20,:,0].astype(int)).min() >= 0
    wall = np.full_like(img, (147,166,177))
    wall[:200] = 255
    light = measure_light(wall)
    assert suggest_recipe(light, scene="classroom").warmth < 0
    assert suggest_recipe(light, scene="stage").warmth == 0


def test_upright_modes_and_smart_crop():
    grid = tilted_grid()
    auto = estimate_upright(grid)
    level = estimate_upright(grid,mode="level")
    vertical = estimate_upright(grid,mode="vertical")
    assert level.straighten == vertical.straighten == auto.straighten
    assert level.perspective_x == level.perspective_y == vertical.perspective_x == 0
    assert vertical.perspective_y == pytest.approx(auto.perspective_y, abs=.3)
    screen = np.full((400,600,3), (48,110,171), np.uint8)
    screen[15:355,65:575] = 248
    face = dict(x=.24, y=.45, w=.08, h=.12)
    full = (0,0,1,1)
    x,y,w,h = suggest_smart_crop(screen,[face],Upright())
    assert 0 < x < .20 and w == pytest.approx(h,abs=.001) and .65 <= w*h < .99
    assert y < .4 and y+h > .7 and x+w > .38
    for faces in ([],[dict(face,x=.001)],[face,dict(face,x=.67)]):
        assert suggest_smart_crop(screen,faces,Upright()) == full
    assert suggest_smart_crop(np.full_like(screen,250),[face],Upright()) == full

def test_title_at_right_edge_limits_implicit_warp(monkeypatch):
    from app.services import upright
    img = np.full((500,800,3),249,np.uint8)
    # Simulate converging screen edges, independently of the title detector.
    monkeypatch.setattr(upright, "_structure", lambda *args: (
        upright._Fit(-.015,-.03,.8,.8), upright._Fit(-.015,-.08,.8,.8)))
    unrestricted = estimate_upright(img)
    for x in range(450,780,36):
        cv2.rectangle(img,(x,92),(x+12,142),(65,55,194),3)
    guarded = estimate_upright(img)
    assert abs(guarded.perspective_x) < abs(unrestricted.perspective_x)
    out = upright.warp_upright(img,guarded)
    assert out[:200,-3:,0].min() > 220


def test_detail_preserves_black_and_white_and_flat_skin():
    surface = np.zeros((360,520,3),np.uint8)
    surface[:,160:380] = (89,127,184)
    surface[:,380:] = 255
    r = Recipe(texture=100,clarity=100,sharpness=100,sharpen_mask=100)
    output = apply_color_pipeline(surface,r)
    assert np.array_equal(output[:,200:340],surface[:,200:340])
    assert output[:,:160].max() == 0 and output[:,380:].min() == 255
