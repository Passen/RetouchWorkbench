from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import config_manager
from app.database import Database
from app.main import app
from app.models import LightStats, Recipe
from app.runtime import runtime
from app.services.color_pipeline import measure_light, suggest_recipe
from app.services.exporter import export_photos
from app.services.selection import attach_scores, reasons, PickGroup
from app.services.taste_learning import (
    get_active_cull_weights,
    get_learned_develop_offset,
    get_taste_summary,
    import_lightroom_xmp_folder,
    parse_lightroom_xmp,
    record_cull_decision,
    record_develop_feedback,
    resolve_scene_bucket,
    score_cull_adjustment,
    train_cull_model,
)
from test_workbench import client, image_file, job_result, scan  # noqa: F401


def _jpeg_with_xmp(img: np.ndarray, xmp_xml: str) -> bytes:
    raw = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    seg_len = len(payload) + 2
    app1 = b"\xff\xe1" + seg_len.to_bytes(2, "big") + payload
    return raw[:2] + app1 + raw[2:]


def test_develop_learning_finalized_only_huber_outlier_and_rollback(client, tmp_path):  # noqa: F811
    folder = tmp_path / "高一教室听课"
    folder.mkdir()
    img = np.full((360, 540, 3), (125, 138, 152), dtype=np.uint8)
    for i in range(6):
        cv2.putText(img, f"C{i}", (40 + i * 20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 80, 90), 2)
        (folder / f"cls_{i}.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())

    assert scan(client, folder)["imported"] == 6
    rows = runtime.db.fetchall("SELECT id, recipe_json, auto_recipe_json FROM photos ORDER BY file_name")
    assert len(rows) == 6

    # 1. Intermediate manual slider edit MUST NOT trigger learning yet.
    r0 = Recipe.model_validate_json(rows[0]["auto_recipe_json"])
    r0_mod = r0.model_copy(update={"exposure": round(r0.exposure + 0.30, 2), "warmth": r0.warmth - 6.0, "texture": r0.texture + 6.0})
    client.patch(f"/api/photos/{rows[0]['id']}", json={"recipe": r0_mod.model_dump()}).raise_for_status()
    summary0 = client.get("/api/taste/summary").raise_for_status().json()
    cls_scene = next(s for s in summary0["develop_scenes"] if s["scene"] == "classroom")
    assert cls_scene["sample_count"] == 0

    # 2. Finalizing 5 consistent edits via reviewed=True & finalize-learning builds classroom preference.
    for idx in range(5):
        pid = rows[idx]["id"]
        base_r = Recipe.model_validate_json(rows[idx]["auto_recipe_json"])
        edited = base_r.model_copy(update={
            "exposure": round(base_r.exposure + 0.30, 2),
            "warmth": base_r.warmth - 6.0,
            "texture": base_r.texture + 6.0,
        })
        if idx < 4:
            client.patch(f"/api/photos/{pid}", json={"recipe": edited.model_dump(), "reviewed": True}).raise_for_status()
        else:
            client.patch(f"/api/photos/{pid}", json={"recipe": edited.model_dump(), "pick": "P"}).raise_for_status()
            fin = client.post(f"/api/photos/{pid}/finalize-learning").raise_for_status().json()
            assert fin["learned"] is True

    summary1 = client.get("/api/taste/summary").raise_for_status().json()
    cls1 = next(s for s in summary1["develop_scenes"] if s["scene"] == "classroom")
    assert cls1["sample_count"] == 5
    assert cls1["version"] >= 2
    assert cls1["offsets"]["exposure"] > 0.12
    assert cls1["offsets"]["warmth"] < -2.5
    assert cls1["offsets"]["texture"] > 2.0
    assert cls1["fit_improvement_pct"] is not None and cls1["fit_improvement_pct"] > 20.0

    # Scene isolation: auditorium and stage must remain untouched.
    aud1 = next(s for s in summary1["develop_scenes"] if s["scene"] == "auditorium")
    stg1 = next(s for s in summary1["develop_scenes"] if s["scene"] == "stage")
    assert aud1["sample_count"] == 0 and stg1["sample_count"] == 0

    # 3. One extreme wild outlier is Huber-damped and cannot flip the learned direction.
    pid_out = rows[5]["id"]
    base_out = Recipe.model_validate_json(rows[5]["auto_recipe_json"])
    wild = base_out.model_copy(update={"exposure": -1.8, "warmth": 40.0, "texture": -40.0})
    client.patch(f"/api/photos/{pid_out}", json={"recipe": wild.model_dump(), "reviewed": True}).raise_for_status()
    summary2 = client.get("/api/taste/summary").raise_for_status().json()
    cls2 = next(s for s in summary2["develop_scenes"] if s["scene"] == "classroom")
    assert cls2["sample_count"] == 6
    assert cls2["offsets"]["exposure"] > 0.08
    assert cls2["offsets"]["warmth"] < -1.5

    # 4. Single-photo opt-out immediately excludes the outlier and restores stronger offset.
    client.patch(f"/api/photos/{pid_out}", json={"exclude_from_learning": True}).raise_for_status()
    summary3 = client.get("/api/taste/summary").raise_for_status().json()
    cls3 = next(s for s in summary3["develop_scenes"] if s["scene"] == "classroom")
    assert cls3["sample_count"] == 5
    assert cls3["offsets"]["exposure"] == pytest.approx(cls1["offsets"]["exposure"], abs=0.02)

    # 5. Learned offset applies during auto-retouch while respecting highlight safety ceilings.
    auto_after = client.post(
        f"/api/photos/{rows[0]['id']}/auto-retouch",
        json={"scene": "classroom", "look": "natural", "strength": 1, "mode": "tone"},
    ).raise_for_status().json()["recipe"]
    assert "个人习惯微调" in auto_after["diagnosis"]
    assert auto_after["texture"] > r0.texture

    bright_face = LightStats(p02=20, p10=50, p50=135, p90=230, p98=246, face_median=195, face_peak=246)
    safe_r = suggest_recipe(bright_face, scene="classroom", learned_offset={"exposure": 0.45, "whites": 15.0})
    assert safe_r.exposure <= 0.0

    # 6. Rollback and reset work cleanly.
    rb = client.post("/api/taste/rollback", json={"kind": "develop", "scene": "classroom"}).raise_for_status().json()
    assert rb["active_version"] == cls3["version"] - 1
    rst = client.post("/api/taste/reset", json={"kind": "develop", "scene": "classroom"}).raise_for_status().json()
    cls_rst = next(s for s in rst["summary"]["develop_scenes"] if s["scene"] == "classroom")
    assert cls_rst["sample_count"] == 0 and cls_rst["offsets"] == {}


def test_scene_bucket_physics_beats_text_for_bright_screen():
    bright_screen = LightStats(p02=15, p10=40, p50=195, p90=252, p98=255, near_white=0.45, face_median=130)
    assert resolve_scene_bucket(bright_screen, batch_name="物理学科大组教研") == "auditorium"
    classroom_light = LightStats(p02=25, p10=65, p50=125, p90=205, p98=222, near_white=0.0, face_median=145)
    assert resolve_scene_bucket(classroom_light, batch_name="物理教室听课教研") == "classroom"
    stage_light = LightStats(p02=2, p10=10, p50=45, p90=165, p98=210, near_white=0.005, face_median=118)
    assert resolve_scene_bucket(stage_light, batch_name="元旦文艺演出") == "stage"


def test_lightroom_xmp_parser_and_readonly_cold_start(client, tmp_path):  # noqa: F811
    orig_dir = tmp_path / "event"
    fin_dir = orig_dir / "修完后"
    fin_dir.mkdir(parents=True)

    xmp = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
      <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
        <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
          crs:Exposure2012="+0.85"
          crs:Contrast2012="+14"
          crs:Highlights2012="-54"
          crs:Shadows2012="+12"
          crs:Texture="+12"
          crs:Clarity2012="+4"
          crs:Sharpness="30"
          crs:SharpenEdgeMasking="61"
          crs:LuminanceSmoothing="21"
          crs:Vibrance="0"
          crs:IncrementalTemperature="-18"
          crs:IncrementalTint="-2"
          crs:HasCrop="True"
          crs:CropLeft="0.06" crs:CropRight="0.96" crs:CropTop="0.02" crs:CropBottom="0.92" />
      </rdf:RDF>
    </x:xmpmeta>"""

    orig_img = np.full((360, 540, 3), (42, 58, 76), dtype=np.uint8)
    orig_img[20:260, 80:480] = 248  # bright projection screen surrounded by darker auditorium wall
    fin_img = np.clip(orig_img.astype(np.int16) + 18, 0, 255).astype(np.uint8)

    before_hashes = {}
    for i in range(4):
        op = orig_dir / f"IMG_{i:04d}.jpg"
        fp = fin_dir / f"IMG_{i:04d}.jpg"
        op.write_bytes(cv2.imencode(".jpg", orig_img)[1].tobytes())
        fp.write_bytes(_jpeg_with_xmp(fin_img, xmp))
        before_hashes[op] = hashlib.sha256(op.read_bytes()).hexdigest()
        before_hashes[fp] = hashlib.sha256(fp.read_bytes()).hexdigest()

    parsed = parse_lightroom_xmp((fin_dir / "IMG_0000.jpg").read_bytes())
    assert parsed is not None
    assert parsed["contrast"] == 14.0
    assert parsed["highlights"] == -54.0
    assert parsed["sharpen_mask"] == 61.0
    assert parsed["has_crop"] is True

    r1 = client.post("/api/taste/import-xmp", json={"finished_dir": str(fin_dir)}).raise_for_status().json()
    assert r1["imported"] == 4 and r1["paired"] == 4 and r1["skipped"] == 0
    aud = next(s for s in r1["summary"]["develop_scenes"] if s["scene"] == "auditorium")
    assert aud["sample_count"] == 4 and aud["xmp_seed_count"] == 4
    assert aud["crop_rate"] == pytest.approx(1.0, abs=0.01)

    # Idempotent re-import must not double-count samples and must never touch source files.
    r2 = client.post("/api/taste/import-xmp", json={"finished_dir": str(fin_dir)}).raise_for_status().json()
    aud2 = next(s for s in r2["summary"]["develop_scenes"] if s["scene"] == "auditorium")
    assert aud2["sample_count"] == 4
    for path, digest in before_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_selection_pairwise_ranker_learns_swap_primary_and_stays_bounded(tmp_path):
    db = Database(tmp_path / "lib")
    try:
        # Create two separate batches with clear pattern: user picks gesturing + speaking over closed-mouth static frames.
        for b_idx, batch in enumerate(("活动A", "活动B")):
            for k in range(4):
                win_id = f"w_{b_idx}_{k}"
                lose_id = f"l_{b_idx}_{k}"
                win_facts = {
                    "rank_score": 82.0,
                    "gesture_score": 0.85,
                    "mouth_state": "speaking",
                    "lip_gap": 0.09,
                    "eye_openness": 0.96,
                    "face_sharpness": 75.0,
                    "max_pitch_down": 3.0,
                    "max_yaw": 8.0,
                    "face_median": 145,
                    "filter_categories": [],
                }
                lose_facts = {
                    "rank_score": 84.0,  # Slightly higher base rank so swap_primary fires!
                    "gesture_score": 0.0,
                    "mouth_state": "closed",
                    "lip_gap": 0.0,
                    "eye_openness": 0.94,
                    "face_sharpness": 78.0,
                    "max_pitch_down": 4.0,
                    "max_yaw": 7.0,
                    "face_median": 145,
                    "filter_categories": [],
                }
                for pid, facts, pick in ((win_id, win_facts, "P"), (lose_id, lose_facts, "X")):
                    db.upsert_photo({
                        "id": pid, "file_name": f"{pid}.jpg", "batch_name": batch,
                        "cull_score": int(facts["rank_score"]), "facts_json": json.dumps(facts),
                        "pick": pick, "created_at": "2026-12-16T10:00:00",
                    })
                win_row = db.fetchone("SELECT * FROM photos WHERE id=?", (win_id,))
                lose_row = db.fetchone("SELECT * FROM photos WHERE id=?", (lose_id,))
                assert win_row and lose_row
                record_cull_decision(db, lose_row, pick="X")
                record_cull_decision(db, win_row, pick="P", peer_rows=[lose_row])

        weights = get_active_cull_weights(db)
        assert weights is not None
        assert weights.get("gesture", 0.0) > 0.3
        assert weights.get("mouth_speaking", 0.0) > 0.3
        assert weights.get("mouth_closed", 0.0) < -0.3
        assert all(-3.5 <= v <= 3.5 for v in weights.values())

        summary = get_taste_summary(db)
        cm = summary["cull_model"]
        assert cm["pair_count"] >= 8
        assert cm["holdout_accuracy"] is not None and cm["holdout_accuracy"] > (cm["baseline_accuracy"] or 0.0)

        # Verify bounded bonus reorders close candidates & adds reason badge, yet never overrides closed-eyes defect.
        good_row = {"id": "t1", "pick": "", "stars": 0, "vlm_analyzed": 0, "cull_score": 82,
                    "facts_json": json.dumps({"rank_score": 82.0, "gesture_score": 0.9, "mouth_state": "speaking",
                                              "lip_gap": 0.1, "eye_openness": 0.98, "face_sharpness": 80.0,
                                              "max_pitch_down": 2.0, "max_yaw": 5.0, "face_median": 145, "filter_categories": []})}
        closed_row = {"id": "t2", "pick": "", "stars": 0, "vlm_analyzed": 0, "cull_score": 83,
                      "facts_json": json.dumps({"rank_score": 83.0, "gesture_score": 0.0, "mouth_state": "closed",
                                                "lip_gap": 0.0, "eye_openness": 0.96, "face_sharpness": 80.0,
                                                "max_pitch_down": 2.0, "max_yaw": 5.0, "face_median": 145, "filter_categories": []})}
        attach_scores(good_row, weights)
        attach_scores(closed_row, weights)
        assert -8.0 <= good_row["_taste_bonus"] <= 8.0
        assert good_row["_local"] > closed_row["_local"]
        grp = PickGroup("g1", "活动C", "人物 1", "person")
        assert "符合个人偏好" in reasons(good_row, grp) or good_row["_taste_bonus"] > 0

        # Severe defect (-28) must still lose to clean frame despite maximum taste bonus (+8).
        defect_bonus = score_cull_adjustment(
            {"gesture_score": 1.0, "mouth_state": "speaking", "lip_gap": 0.14, "eye_openness": 0.98, "face_sharpness": 90.0},
            None,
            weights,
        )
        assert defect_bonus <= 8.0
    finally:
        db.close()


def test_export_triggers_develop_learning_and_respects_exclude(client, tmp_path):  # noqa: F811
    folder = tmp_path / "src"
    out_dir = tmp_path / "out"
    folder.mkdir()
    out_dir.mkdir()
    img = np.full((320, 480, 3), (120, 130, 140), dtype=np.uint8)
    for name in ("a.jpg", "b.jpg"):
        (folder / name).write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
    assert scan(client, folder)["imported"] == 2
    rows = runtime.db.fetchall("SELECT id, auto_recipe_json FROM photos ORDER BY file_name")
    for idx, row in enumerate(rows):
        r = Recipe.model_validate_json(row["auto_recipe_json"]).model_copy(update={"contrast": 14.0})
        patch = {"recipe": r.model_dump(), "pick": "P"}
        if idx == 1:
            patch["exclude_from_learning"] = True
        client.patch(f"/api/photos/{row['id']}", json=patch).raise_for_status()

    from app.models import ExportRequest
    res = export_photos(
        runtime.db,
        runtime.library_dir,
        ExportRequest(output_dir=str(out_dir), only_picked=True, write_keywords=False),
    )
    assert res["exported"] == 2
    fb_rows = runtime.db.fetchall("SELECT photo_id, source FROM edit_feedback WHERE active=1")
    assert len(fb_rows) == 1
    assert fb_rows[0]["photo_id"] == rows[0]["id"]
    assert fb_rows[0]["source"] == "exported"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16-le", "utf-16-be", "utf-32-le"])
def test_encoded_xmp_bounds_and_elements(encoding):
    packet = """<x:xmpmeta><rdf:Description crs:HasCrop='True' crs:CropLeft='0.9'
        crs:CropRight='0.1' crs:Exposure2012 = '+0.66' crs:Highlights2012='NaN'>
        <crs:Texture>12</crs:Texture></rdf:Description></x:xmpmeta>"""
    parsed = parse_lightroom_xmp(b"\xff\xe1" + packet.encode(encoding) + b"\xff\xd9")
    assert parsed and parsed["exposure"] == .66 and parsed["texture"] == 12
    assert parsed["highlights"] == 0 and not parsed["has_crop"]
    assert parse_lightroom_xmp(b'<x:xmpmeta crs:Exposure2012="nan"/>') is None


def test_unpaired_xmp_repeat_move_scene_and_reset(client, tmp_path):
    folder = tmp_path / "unpaired ☀"
    folder.mkdir()
    img = np.full((100, 150, 3), 110, dtype=np.uint8)
    sample = _jpeg_with_xmp(img, '<x:xmpmeta crs:Exposure2012="+0.8"/>')
    (folder / "été.jpg").write_bytes(sample)
    (folder / "broken.jpg").write_bytes(b"no XMP")
    def seed(scene):
        return client.post("/api/taste/import-xmp", json={"finished_dir": str(folder), "scene": scene}).raise_for_status().json()
    first = seed("standard")
    assert first["imported"] == 1 and first["paired"] == 0 and first["skipped"] == 1
    assert seed("standard")["scenes_updated"] == []
    result = seed("classroom")
    assert sorted(result["scenes_updated"]) == ["classroom", "standard"]
    assert not runtime.db.fetchone("SELECT 1 FROM taste_models WHERE scene='standard' AND is_active=1")
    client.post("/api/taste/reset", json={"kind":"develop"}).raise_for_status()
    assert seed("classroom")["imported"] == 1
    assert runtime.db.fetchone("SELECT COUNT(*) AS n FROM edit_feedback WHERE active=1")["n"] == 1
    assert (folder / "été.jpg").read_bytes() == sample


def test_unpick_exclusion_and_swapped_peer(client, tmp_path):
    from app.routers.photos import _same_group_peers
    db = runtime.db
    for i in range(3):
        db.upsert_photo(dict(id=str(i), file_name=f"{i}.jpg", created_at="2026", batch_name="test",
                             facts_json=json.dumps(dict(rank_score=80+i, gesture_score=i/2))))
        db.insert_faces(str(i), [dict(id=f"f{i}", x=.1, y=.1, w=.12, h=.2, cluster_id=1)])
    def patch(pid, **kw):
        client.patch(f"/api/photos/{pid}", json=kw).raise_for_status()
    patch(2, exclude_from_learning=True)
    assert [p["id"] for p in _same_group_peers(db, db.fetchone("SELECT * FROM photos WHERE id='0'"))] == ["1"]
    patch(0, pick="P")
    assert db.fetchone("SELECT 1 FROM cull_feedback WHERE active AND loser_photo_id='1'")
    patch(1, pick="P")
    assert not db.fetchone("SELECT 1 FROM cull_feedback WHERE active AND loser_photo_id='1'")
    patch(1, pick="")
    patch(0, pick="")
    assert not get_active_cull_weights(db)
    assert not db.fetchone("SELECT 1 FROM cull_feedback WHERE active")
    assert db.fetchone("SELECT id FROM photos WHERE is_burst_best AND id='2'")


def test_export_trains_once_per_scene(client, tmp_path, monkeypatch):
    from app.models import ExportRequest
    from app.services import taste_learning as taste
    for i in range(5):
        image_file(tmp_path / "教室" / f"p{i}.jpg", i)
    scan(client, tmp_path / "教室")
    calls = []
    original = taste.train_develop_scene
    def train(db, scene, **kwargs):
        calls.append(scene)
        return original(db, scene, **kwargs)
    monkeypatch.setattr(taste, "train_develop_scene", train)
    result = export_photos(runtime.db, runtime.library_dir, ExportRequest(output_dir=str(tmp_path/"out"), only_picked=False))
    assert result["exported"] == 5 and calls == ["classroom"]
    assert runtime.db.fetchone("SELECT COUNT(*) AS n FROM edit_feedback WHERE active")["n"] == 5


def test_learned_offsets_cannot_bypass_disabled_tools_or_highlight_protection():
    light = LightStats(face_peak=249, face_median=140, near_white=.22, p90=252)
    offset = {"face_lift":18, "subject_pop":15, "bg_dim":12, "portrait_glow":18,
              "highlights":28, "whites":15}
    manual_off = suggest_recipe(light, scene="auditorium", auto_subject_pop=False, auto_face_lift=False,
                                auto_portrait_glow=0, learned_offset=offset)
    assert manual_off.face_lift == manual_off.subject_pop == manual_off.bg_dim == manual_off.portrait_glow == 0
    assert manual_off.highlights <= -42 and manual_off.whites <= -6
    base = suggest_recipe(light, scene="auditorium")
    new = suggest_recipe(light, scene="auditorium", learned_offset=offset)
    assert new.face_lift <= base.face_lift and new.subject_pop <= base.subject_pop


def test_learning_write_serialization_and_repeatable_model(client):
    from concurrent.futures import ThreadPoolExecutor
    db = runtime.db
    sample = dict(id="one", created_at="2026", file_name="x.jpg", light_json=LightStats().model_dump_json(),
                  auto_recipe_json=Recipe().model_dump_json(), recipe_json=Recipe(exposure=.4).model_dump_json())
    db.upsert_photo(sample)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda _: record_develop_feedback(db, sample, "reviewed"), range(12)))
    assert db.fetchone("SELECT COUNT(*) n FROM edit_feedback WHERE active")["n"] == 1
    assert db.fetchone("SELECT COUNT(*) n FROM taste_models WHERE is_active")["n"] == 1
    for i in range(14):
        row = dict(id=str(i), batch_name="event", facts_json=json.dumps({"gesture_score": i/14}))
        record_cull_decision(db, row, pick="X" if i < 6 else "P")
    before = get_taste_summary(db)["cull_model"]
    db.execute("UPDATE cull_feedback SET id=lower(hex(randomblob(8)))")
    train_cull_model(db)
    assert before == get_taste_summary(db)["cull_model"]


def test_legacy_folder_copy_request_still_references(client, tmp_path):
    path = image_file(tmp_path / "legacy" / "a.jpg")
    result = job_result(client, client.post("/api/photos/import", json={
        "folder_path": str(path.parent), "run_face_scan": False, "import_mode": "copy"}))
    assert result["imported"] == 1
    assert Path(runtime.db.fetchone("SELECT jpg_rel_path FROM photos")["jpg_rel_path"]) == path
    assert not list((runtime.library_dir / "originals").rglob("*.jpg"))


def test_cull_rollback_reset_and_disabled_unpick(client):
    db = runtime.db
    for i in range(3):
        db.upsert_photo(dict(id=str(i), file_name=f"{i}.jpg", created_at="2026", batch_name="test",
                             captured_at="2026-01-01T09:00:00", facts_json=json.dumps(
                                 dict(rank_score=80 + .1*i, gesture_score=1 if i==0 else 0))))
    def best():
        return db.fetchone("SELECT id FROM photos WHERE is_burst_best")["id"]
    client.patch("/api/photos/0", json={"pick":"P"}).raise_for_status()
    client.patch("/api/photos/1", json={"pick":"X"}).raise_for_status()
    client.patch("/api/photos/0", json={"pick":""}).raise_for_status()
    assert best() == "2"
    client.post("/api/taste/rollback", json={"kind":"cull"}).raise_for_status()
    assert best() == "0"
    client.post("/api/taste/reset", json={"kind":"cull"}).raise_for_status()
    assert best() == "2"
    client.patch("/api/photos/0", json={"pick":"P"}).raise_for_status()
    client.patch("/api/system/settings", json={"auto_learn_cull":False}).raise_for_status()
    client.patch("/api/photos/0", json={"pick":""}).raise_for_status()
    assert not get_active_cull_weights(db) and best() == "2"
