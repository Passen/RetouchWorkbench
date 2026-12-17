from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import piexif
import pytest
from fastapi.testclient import TestClient

from app.config import config_manager
from app.database import Database, now_iso
from app.main import app
from app.models import Recipe
from app.runtime import runtime
from app.services.color_pipeline import LOOKS, SCENES, apply_color_pipeline, measure_light, suggest_recipe
from app.services.culling import evaluate_cull_facts_from_metrics, recull_library
from app.services.face_learning import ActiveFaceLearner
from app.services.geometry_portrait import apply_geometry, estimate_horizon_angle, render_photo_recipe


def _make_campus_stage_image(tilt_deg: float = 0.0, brightness: float = 1.0) -> np.ndarray:
    """Create a synthetic auditorium/stage photo with clean architectural lines for horizon & tone tests."""
    img = np.full((600, 900, 3), (45, 55, 70), dtype=np.uint8)
    # Red banner & podium lines
    cv2.rectangle(img, (80, 70), (820, 150), (35, 35, 195), -1)
    cv2.line(img, (50, 420), (850, 420), (210, 215, 220), 4)
    cv2.line(img, (100, 160), (800, 160), (225, 225, 225), 3)
    cv2.line(img, (180, 160), (180, 520), (185, 190, 195), 4)
    cv2.line(img, (720, 160), (720, 520), (185, 190, 195), 4)
    # Bright presentation screen
    cv2.rectangle(img, (260, 180), (640, 380), (235, 238, 242), -1)
    if brightness != 1.0:
        img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    if abs(tilt_deg) > 0.01:
        m = cv2.getRotationMatrix2D((450, 300), -tilt_deg, 1.0)
        img = cv2.warpAffine(img, m, (900, 600), borderMode=cv2.BORDER_REFLECT_101)
    return img


def test_color_pipeline_neutral_and_looks():
    img = _make_campus_stage_image(brightness=0.85)
    neutral = apply_color_pipeline(img, Recipe())
    assert np.array_equal(img, neutral), "Neutral recipe must leave pixels untouched"

    stats = measure_light(img)
    assert stats.red_area > 0.05
    for scene in SCENES:
        for look in LOOKS:
            r = suggest_recipe(stats, strength=1, scene=scene, look=look)
            out = apply_color_pipeline(img, r)
            assert out.shape == img.shape
            assert out.dtype == np.uint8


def test_horizon_straighten_detection_and_crop():
    tilted = _make_campus_stage_image(tilt_deg=2.6)
    est = estimate_horizon_angle(tilted)
    assert 1.5 <= est <= 3.8, f"Expected ~2.6 deg, got {est}"
    leveled = apply_geometry(tilted, Recipe(straighten=est))
    # Inscribed crop removes black borders cleanly
    assert leveled.shape[0] > 450 and leveled.shape[1] > 700
    assert float(leveled[0, 0].sum()) > 10.0


def test_face_engine_gpu_ready():
    models_dir = Path(config_manager.settings.models_dir)
    if not (models_dir / "buffalo_l" / "det_10g.onnx").is_file():
        pytest.skip("ONNX models not downloaded yet (run scripts/download_models.py)")
    st = runtime.face_engine.status()
    assert st["ready"] is True
    assert st["backend"] == "insightface_buffalo_l"
    assert st["embedding_dim"] == 512
    assert st["has_landmarks_106"] is True


def test_active_face_learning_cluster_reject_and_retrain(tmp_path: Path):
    db = Database(tmp_path / "lib_face")
    try:
        # Insert 1 dummy photo
        db.upsert_photo(
            {
                "id": "p1" * 32,
                "file_name": "meeting_01.jpg",
                "batch_name": "校庆大会",
                "captured_at": "2026-12-15T10:00:00",
                "width": 1600,
                "height": 1000,
                "created_at": now_iso(),
            }
        )
        rng = np.random.default_rng(123)
        base_a = rng.normal(size=512).astype(np.float32)
        base_a /= np.linalg.norm(base_a)
        base_b = rng.normal(size=512).astype(np.float32)
        base_b /= np.linalg.norm(base_b)

        def perturb(v: np.ndarray, noise: float = 0.015) -> np.ndarray:
            out = v + rng.normal(scale=noise, size=512).astype(np.float32)
            return out / np.linalg.norm(out)

        # Lookalike C sits near A (~0.68 cosine similarity)
        lookalike_c = 0.72 * base_a + 0.69 * base_b
        lookalike_c /= np.linalg.norm(lookalike_c)

        faces = [
            {"id": "fa1", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_a, 0.015), "salience_score": 0.9},
            {"id": "fa2", "x": 0.2, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_a, 0.015), "salience_score": 0.85},
            {"id": "fa3_new", "x": 0.3, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_a, 0.015), "salience_score": 0.85},
            {"id": "fc_wrong", "x": 0.4, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": lookalike_c.astype(np.float32), "salience_score": 0.8},
            {"id": "fb1", "x": 0.5, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_b, 0.015), "salience_score": 0.9},
            {"id": "fb2", "x": 0.6, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_b, 0.015), "salience_score": 0.85},
            {"id": "fb3_new", "x": 0.7, "y": 0.1, "w": 0.1, "h": 0.1, "embedding": perturb(base_b, 0.015), "salience_score": 0.85},
        ]
        db.insert_faces("p1" * 32, faces)

        learner = ActiveFaceLearner(db, config_manager.settings)
        # Step 1: Unsupervised initial clustering
        s1 = learner.retrain_and_reclassify()
        assert s1["unassigned_clusters"] >= 2
        fa1 = db.fetchone("SELECT cluster_id FROM faces WHERE id='fa1'")
        fa2 = db.fetchone("SELECT cluster_id FROM faces WHERE id='fa2'")
        fb1 = db.fetchone("SELECT cluster_id FROM faces WHERE id='fb1'")
        assert fa1["cluster_id"] == fa2["cluster_id"]
        assert fa1["cluster_id"] != fb1["cluster_id"]

        # Step 2: Human labels fa1, fa2 as 张校长, fb1, fb2 as 李主任, and rejects fc_wrong from 张校长
        pa = db.get_or_create_person("张校长", "校领导")
        pb = db.get_or_create_person("李主任", "教务处")
        for fid in ("fa1", "fa2"):
            db.execute("UPDATE faces SET person_id=?, assignment_source='manual', confidence=1.0 WHERE id=?", (pa["id"], fid))
            db.add_feedback(fid, pa["id"], "confirmed")
        for fid in ("fb1", "fb2"):
            db.execute("UPDATE faces SET person_id=?, assignment_source='manual', confidence=1.0 WHERE id=?", (pb["id"], fid))
            db.add_feedback(fid, pb["id"], "confirmed")
        # Hard negative: user explicitly rejects fc_wrong from 张校长
        db.add_feedback("fc_wrong", pa["id"], "rejected")

        # Step 3: Retrain & auto-classify remaining faces!
        s2 = learner.retrain_and_reclassify()
        assert s2["classifier_active"] is True
        assert s2["hard_negatives"] == 1

        fa3 = db.fetchone("SELECT person_id, assignment_source FROM faces WHERE id='fa3_new'")
        fb3 = db.fetchone("SELECT person_id, assignment_source FROM faces WHERE id='fb3_new'")
        fc = db.fetchone("SELECT person_id, suggested_person_id, assignment_source FROM faces WHERE id='fc_wrong'")

        assert fa3["person_id"] == pa["id"] and fa3["assignment_source"] == "auto"
        assert fb3["person_id"] == pb["id"] and fb3["assignment_source"] == "auto"
        assert fc["person_id"] != pa["id"] and fc["suggested_person_id"] != pa["id"]
    finally:
        db.close()


def test_full_api_import_review_sync_export(tmp_path: Path):
    prev_lib = config_manager.settings.library_dir
    test_lib = tmp_path / "managed_library"
    src_dir = tmp_path / "2026-12-15 校庆表彰大会"
    out_dir = tmp_path / "export_out"
    src_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    # Create 3 synthetic campus photos (2 burst shots + 1 distinct shot)
    for i, b in enumerate((0.8, 0.95, 1.05)):
        im = _make_campus_stage_image(tilt_deg=2.0 if i == 0 else 0.0, brightness=b)
        if i == 2:
            cv2.circle(im, (450, 300), 120, (120, 180, 90), -1)
        p = src_dir / f"IMG_000{i+1}.jpg"
        ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        assert ok
        p.write_bytes(buf.tobytes())

    runtime.reload_library(str(test_lib))
    try:
        client = TestClient(app, base_url="http://127.0.0.1")

        # 1. Import via API
        r = client.post(
            "/api/photos/import",
            json={"folder_path": str(src_dir), "run_face_scan": True, "import_mode": "copy"},
        )
        assert r.status_code == 200
        job_id = r.json()["id"]
        for _ in range(100):
            jr = client.get(f"/api/system/jobs/{job_id}").json()
            if jr["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert jr["status"] == "done", jr
        assert jr["result"]["imported"] == 3

        # 2. List photos & verify managed originals exist
        listed = client.get("/api/photos").json()
        assert listed["total"] == 3
        p0 = listed["items"][0]
        p1 = listed["items"][1]

        # 3. Thumbnail & instant live preview
        assert client.get(f"/api/photos/{p0['id']}/thumb").status_code == 200
        assert client.get(f"/api/photos/{p0['id']}/preview").status_code == 200
        live = client.post(
            f"/api/photos/{p0['id']}/preview",
            json=Recipe(exposure=0.35, face_lift=25, straighten=1.5).model_dump(),
        )
        assert live.status_code == 200 and len(live.content) > 5000

        # 4. Pick, edit & batch sync
        client.patch(
            f"/api/photos/{p0['id']}",
            json={"pick": "P", "stars": 5, "tags": "校庆 主席台", "recipe": Recipe(exposure=0.25, vibrance=12).model_dump()},
        )
        client.patch(f"/api/photos/{p1['id']}", json={"pick": "P"})
        sync_res = client.post(
            "/api/photos/batch-sync",
            json={"source_photo_id": p0["id"], "same_scene_auto": True, "time_window_minutes": 30},
        ).json()
        assert sync_res["synced"] >= 1

        # 5. Multi-style compare
        comp = client.post(f"/api/photos/{p0['id']}/compare-looks").json()
        assert len(comp) >= 6

        # 6. Export with Windows UTF-16 XPKeywords EXIF verification
        exp = client.post(
            "/api/photos/export",
            json={
                "only_picked": True,
                "output_dir": str(out_dir),
                "specs": [{"name": "公众号", "max_side": 1280, "quality": 90}],
                "write_keywords": True,
            },
        ).json()
        for _ in range(100):
            ej = client.get(f"/api/system/jobs/{exp['id']}").json()
            if ej["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert ej["status"] == "done"
        assert ej["result"]["exported"] == 2
        exported_files = list(Path(ej["result"]["output_dir"]).rglob("*.jpg"))
        assert len(exported_files) == 2
        exif = piexif.load(str(exported_files[0]))
        assert b"RetouchWorkbench" in exif["0th"][piexif.ImageIFD.Software]
    finally:
        runtime.reload_library(prev_lib)


def test_culling_allows_natural_open_speaking_but_filters_pucker_and_head_down():
    # 1. Leader speaking naturally with wide open mouth -> MUST PASS!
    natural_open = evaluate_cull_facts_from_metrics(
        130.0, 0.01, 0.01, 140.0,
        faces=[{
            "sharpness": 85.0, "salience_score": 0.9, "is_background": False,
            "ear": 0.28, "mar": 0.56, "mouth_pucker": 0.02, "mouth_width_ratio": 0.85,
            "mouth_skew": 2.0, "yaw": 5.0, "pitch": 8.0,
        }],
    )
    assert natural_open.filter_categories == []
    assert natural_open.score >= 95

    # 2. Puckered mouth (撅嘴 / 嘟嘴) -> FILTERED under mouth_bad
    puckered = evaluate_cull_facts_from_metrics(
        130.0, 0.01, 0.01, 140.0,
        faces=[{
            "sharpness": 85.0, "salience_score": 0.9, "is_background": False,
            "ear": 0.28, "mar": 0.52, "mouth_pucker": 0.72, "mouth_width_ratio": 0.57,
            "mouth_skew": 3.0, "yaw": 4.0, "pitch": 7.0,
        }],
    )
    assert "mouth_bad" in puckered.filter_categories
    assert any("撅嘴" in f for f in puckered.flags)

    # 3. Looking down while speaking (讲话低头) -> FILTERED under head_down
    head_down = evaluate_cull_facts_from_metrics(
        130.0, 0.01, 0.01, 140.0,
        faces=[{
            "sharpness": 85.0, "salience_score": 0.9, "is_background": False,
            "ear": 0.26, "mar": 0.32, "mouth_pucker": 0.0, "mouth_width_ratio": 0.80,
            "mouth_skew": 1.0, "yaw": 3.0, "pitch": 26.5,
        }],
    )
    assert "head_down" in head_down.filter_categories
    assert any("低头" in f for f in head_down.flags)
    assert head_down.score <= 75


def test_ai_filtered_categories_and_rescue_flow(tmp_path: Path):
    prev_lib = config_manager.settings.library_dir
    runtime.reload_library(str(tmp_path / "filter_lib"))
    try:
        db = runtime.db
        base_facts = json.dumps({"luma": 130, "dark_ratio": 0.01, "white_ratio": 0.01, "global_sharpness": 120, "horizon_angle": 0})
        specs = [
            ("a" * 64, "good_speech.jpg", "2026-12-15T09:00:00", {"sharpness": 80, "ear": 0.28, "mouth_pucker": 0.0, "mouth_skew": 1.5, "yaw": 4.0, "pitch": 6.0}),
            ("b" * 64, "pucker_speech.jpg", "2026-12-15T09:01:00", {"sharpness": 80, "ear": 0.28, "mouth_pucker": 0.75, "mouth_skew": 2.0, "yaw": 4.0, "pitch": 6.0}),
            ("c" * 64, "head_down.jpg", "2026-12-15T09:02:00", {"sharpness": 80, "ear": 0.26, "mouth_pucker": 0.0, "mouth_skew": 1.0, "yaw": 4.0, "pitch": 27.0}),
            ("d" * 64, "blink.jpg", "2026-12-15T09:03:00", {"sharpness": 80, "ear": 0.13, "mouth_pucker": 0.0, "mouth_skew": 1.0, "yaw": 4.0, "pitch": 5.0}),
        ]
        for idx, (pid, fname, ts, fmetrics) in enumerate(specs):
            db.upsert_photo({
                "id": pid, "file_name": fname, "batch_name": "领导讲话",
                "captured_at": ts, "width": 1200, "height": 800, "dhash": str(idx * 99999999),
                "facts_json": base_facts, "created_at": now_iso(),
            })
            db.insert_faces(pid, [{
                "id": f"f_{idx}", "x": 0.4, "y": 0.2, "w": 0.2, "h": 0.25,
                "salience_score": 0.9, "is_background": False, **fmetrics,
            }])

        client = TestClient(app, base_url="http://127.0.0.1")
        rc = client.post("/api/photos/re-cull").json()
        assert rc["updated"] == 4
        assert rc["ai_filtered"] == 3

        # Inspect categorized AI-filtered counts
        all_filt = client.get("/api/photos?bucket=ai_filtered").json()
        assert all_filt["total"] == 3
        assert all_filt["filter_counts"]["mouth_bad"] == 1
        assert all_filt["filter_counts"]["head_down"] == 1
        assert all_filt["filter_counts"]["eyes_closed"] == 1

        # Filter specifically by mouth_bad (撅嘴)
        only_mouth = client.get("/api/photos?bucket=ai_filtered&filter_category=mouth_bad").json()
        assert [i["file_name"] for i in only_mouth["items"]] == ["pucker_speech.jpg"]

        # Filter specifically by head_down (讲话低头)
        only_down = client.get("/api/photos?bucket=ai_filtered&filter_category=head_down").json()
        assert [i["file_name"] for i in only_down["items"]] == ["head_down.jpg"]

        # Rescue head_down photo (捞回入选)
        client.patch(f"/api/photos/{'c'*64}", json={"pick": "P"})
        after_rescue = client.get("/api/photos?bucket=ai_filtered").json()
        assert after_rescue["total"] == 2
        assert after_rescue["filter_counts"]["head_down"] == 0
        # Still inspectable when include_rescued=true
        with_rescued = client.get("/api/photos?bucket=ai_filtered&include_rescued=true").json()
        assert with_rescued["total"] == 3

        # Editorial Report API groups recommended vs filtered cleanly
        rep = client.get("/api/photos/report?batch=领导讲话").json()
        assert rep["summary"]["total"] == 4
        assert rep["summary"]["filtered_count"] == 2
        assert rep["summary"]["recommended_count"] >= 1
        assert rep["filter_counts"]["mouth_bad"] == 1
        assert rep["filter_counts"]["eyes_closed"] == 1
        assert len(rep["segments"]) >= 1
    finally:
        runtime.reload_library(prev_lib)


def test_commercial_portrait_retouch_and_modnet_matting(tmp_path: Path):
    from app.services.vlm_advisor import _extract_json_obj

    # 1. Verify VLM markdown-fenced JSON parsing
    parsed = _extract_json_obj('```json\n{"event_segment": "领导致辞", "aesthetic_score": 92, "publish_tier": "hero", "issues": [], "ai_comment": "神态自然端庄"}\n```')
    assert parsed["event_segment"] == "领导致辞" and parsed["aesthetic_score"] == 92

    # 2. Verify portrait retouch & optional MODNet matting (gracefully handles absent optional model)
    from app.services.portrait_studio import apply_subject_background_lighting

    img = _make_campus_stage_image(tilt_deg=0.0, brightness=0.78)
    # Paint a realistic warm skin-tone portrait with subtle texture & specular sheen
    cv2.ellipse(img, (450, 490), (140, 120), 0, 0, 360, (65, 75, 95), -1)
    cv2.ellipse(img, (450, 295), (90, 115), 0, 0, 360, (120, 150, 190), -1)
    rng = np.random.default_rng(7)
    noise = rng.integers(-14, 15, size=(220, 180, 3), dtype=np.int16)
    roi = img[185:405, 360:540].astype(np.int16)
    img[185:405, 360:540] = np.clip(roi + noise, 0, 255).astype(np.uint8)
    cv2.ellipse(img, (450, 255), (38, 20), 0, 0, 360, (215, 228, 245), -1)
    cv2.circle(img, (418, 285), 9, (45, 45, 50), -1)
    cv2.circle(img, (482, 285), 9, (45, 45, 50), -1)

    # Verify subject/background separation math directly with a synthetic matte
    alpha = np.zeros(img.shape[:2], dtype=np.float32)
    cv2.ellipse(alpha, (450, 380), (140, 210), 0, 0, 360, 1.0, -1)
    lit = apply_subject_background_lighting(img, alpha, subject_pop=35, bg_dim=20)
    lit_diff = float(np.abs(lit.astype(np.float32) - img.astype(np.float32)).mean())
    assert 0.5 < lit_diff < 25.0, f"Expected meaningful subject/background delta, got {lit_diff}"

    faces = [{"x": 0.40, "y": 0.30, "w": 0.20, "h": 0.38, "is_background": False}]
    recipe = Recipe(face_lift=30, portrait_glow=55, de_shine=45, eye_bright=40, subject_pop=35, bg_dim=20)
    out = render_photo_recipe(img, recipe, faces, matte_engine=runtime.matte_engine, matte_cache_key="synth_test")
    assert out.shape == img.shape
    face_diff = float(np.abs(out[180:408, 360:540].astype(np.float32) - img[180:408, 360:540].astype(np.float32)).mean())
    assert 1.0 < face_diff < 40.0, f"Expected natural tasteful face retouch delta, got {face_diff}"
    if (Path(config_manager.settings.models_dir) / "segmentation" / "modnet_portrait.onnx").is_file():
        assert runtime.matte_engine.ready is True
