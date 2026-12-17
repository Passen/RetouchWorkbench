"""Batch selection regression tests, independent of user data and external services."""
import json
import threading

import cv2
import numpy as np
import pytest

from app.services import face_engine as fe
from app.services.culling import evaluate_cull_facts_from_metrics as evaluate


def subject(**kwargs):
    return dict(dict(x=.4, y=.25, w=.13, h=.18, sharpness=115, ear=.27, mar=.51,
                     mouth_pucker=.06, mouth_skew=2, yaw=7, pitch=5, lip_gap=.10), **kwargs)


def test_white_screen_and_distant_eyes():
    for median in (80, 192, 230):
        assert "exposure_bad" not in evaluate(245, .24, .82, 90, [subject()], face_median=median).filter_categories
    for median in (32, 246):
        assert "exposure_bad" in evaluate(145, 0, 0, 90, [subject()], face_median=median).filter_categories
    assert "exposure_bad" in evaluate(245, 0, .66, 90, []).filter_categories
    assert "eyes_closed" not in evaluate(130, .02, .01, 100, [subject(w=.015, ear=.06)]).filter_categories


def test_pose_bad_solution_falls_back(monkeypatch):
    five = np.array([[120, 90], [160, 90], [140, 114], [125, 130], [155, 130]], np.float64)
    bad = np.array([[1.32], [0.], [0.]])
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **k: (True, bad, np.array([[0.], [0.], [1000.]])))
    points = np.full((106, 2), 150.)
    points[35], points[93] = five[0], five[1]
    assert fe._estimate_pose_from_106(points, five, 800, 600) == fe._estimate_pose_from_kps5(five)


def test_mouth_and_gesture_are_rank_signals():
    hand = np.full((400, 600, 3), 235, np.uint8)
    f = subject()
    cv2.rectangle(hand, (218, 156), (349, 283), (33, 33, 40), -1)
    cv2.rectangle(hand, (100, 260), (490, 399), (14, 29, 94), -1)
    assert fe.gesture_score(hand, f, [f]) == 0
    cv2.ellipse(hand, (224, 215), (15, 22), 0, 0, 360, (81, 131, 170), -1)
    gesture = fe.gesture_score(hand, f, [f])
    assert .34 < gesture <= 1
    def score(face, g=0):
        return evaluate(130, .01, .01, 130, [face], gesture_score=g)
    tight = score(subject(mar=.31, lip_gap=0))
    assert not tight.filter_categories and tight.mouth_state == "closed"
    assert score(f, gesture).rank_score > score(f).rank_score > tight.rank_score
    assert score(f).mouth_state == "speaking"
    assert "mouth_bad" in score(subject(mouth_pucker=.75)).filter_categories


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.config import AppSettings, config_manager
    from app.main import app
    from app.runtime import runtime

    monkeypatch.setattr(config_manager, "path", tmp_path / "config.json")
    monkeypatch.setattr(config_manager, "_settings", AppSettings(library_dir=str(tmp_path / "studio")))
    monkeypatch.setattr(runtime, "_db", None)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c, runtime.db
    runtime.db.close()


def shoot(db, key, who, second, *, batch="activity", person=None, **metrics):
    from app.database import now_iso
    vec = np.zeros(512, dtype=np.float32)
    vec[who] = 1.
    facts = dict(global_sharpness=140, face_median=128, luma=220, white_ratio=.46,
                 gesture_score=metrics.pop("gesture_score", 0), lip_gap=.09)
    db.upsert_photo(dict(id=key, file_name=key+".jpg", batch_name=batch, dhash="18",
                         facts_json=json.dumps(facts), created_at=now_iso(),
                         captured_at=f"2026-05-11T12:00:{second:02d}"))
    db.insert_faces(key, [subject(id="face-"+key, person_id=person, embedding=vec, **metrics)])


def test_relative_ear_and_person_guarantee_in_report(studio):
    c, db = studio
    name = db.get_or_create_person("王老师")["id"]
    for i, ear in enumerate([.18, .19, .17, .14, .099]):
        shoot(db, f"a{i}", 0, i*5, person=name, ear=ear)
    for i in range(3):
        shoot(db, f"b{i}", 1, i*5, pitch=22+i)
        shoot(db, f"c{i}", 2, i*5, ear=.31, gesture_score=i/2)
    shoot(db, "wide", 1, 9, ear=.01, w=.019)
    shoot(db, "other", 1, 12, batch="separate")
    shoot(db, "rejected", 3, 12)
    db.update_photo_fields("rejected", {"pick": "X"})
    assert c.post("/api/photos/re-cull").raise_for_status().json()["updated"] == 14
    all_rows = {r["id"]: r for r in db.fetchall("SELECT * FROM photos")}
    assert .18 <= json.loads(all_rows["a3"]["facts_json"])["ear_reference"] <= .19
    assert not all_rows["a3"]["ai_filtered"] and all_rows["a4"]["ai_filtered"]
    assert not all_rows["wide"]["ai_filtered"]
    assert not all_rows["b0"]["ai_filtered"] and "保底" in all_rows["b0"]["cull_flags_json"]
    assert all_rows["b1"]["ai_filtered"]
    report = c.get("/api/photos/report?batch=activity").raise_for_status().json()
    assert "embedding" not in json.dumps(report)
    assert {"summary", "segments", "all_recommended", "key_people", "filter_counts"} <= report.keys()
    groups = report["person_picks"]
    assert {g["label"] for g in groups} == {"王老师", "人物 1", "人物 2", "会场全景"}
    assert len({g["group_id"] for g in groups}) == 4
    for g in groups:
        assert g["cover_url"] and g["reasons"]
        p = g["primary"]
        assert not p["ai_filtered"] and p["id"] in {x["id"] for x in report["all_recommended"]}
        assert len(g["alternatives"]) == min(3, g["total_photos"]-1)
        assert all(a["id"][0] == p["id"][0] and a["id"] != p["id"] for a in g["alternatives"])
    assert "c2" in {g["primary"]["id"] for g in groups}
    assert len(c.get("/api/photos/report").json()["person_picks"]) == 5
    assert not c.get("/api/photos/report?batch=empty").json()["person_picks"]
    c.patch("/api/photos/b0", json={"pick": "X"}).raise_for_status()
    assert not db.fetchone("SELECT ai_filtered FROM photos WHERE id='b1'")["ai_filtered"]


def test_candidate_routing_respects_batch_moments_and_cost(studio, monkeypatch):
    from app.config import config_manager
    from app.routers import photos
    from app.models import JobState
    c, db = studio
    for who in range(2):
        for i, second in enumerate([1, 1, 6, 12, 17, 22, 27]):
            shoot(db, f"{who}-{i}", who, second, ear=.04 if i == 6 else .24, pitch=4+i)
    shoot(db, "other", 1, 1, batch="excluded")
    shoot(db, "wide", 1, 12, w=.019)
    c.post("/api/photos/re-cull").raise_for_status()
    config_manager.settings.vlm_enabled = True
    visited = []
    monkeypatch.setattr(photos, "resolve_source_path", lambda directory, row: row["id"])
    def image(key, **kwargs):
        visited.append(key)
        return np.zeros((200, 300, 3), np.uint8)
    monkeypatch.setattr(photos, "decode_image_bgr", image)
    def analyze(*args, **kwargs):
        return dict(event_segment="领导致辞", aesthetic_score=96 if visited[-1].endswith("-2") else 79,
                    publish_tier="pick", ai_comment="自然", issues=[], has_gesture=True)
    monkeypatch.setattr(photos, "analyze_photo_with_vlm", analyze)
    job = JobState(id="test", kind="test", status="running", message="")
    def run():
        return photos._run_vlm_for_batch("activity", True, job, threading.Event())
    assert run()["analyzed"] == 7
    assert set(visited) == {"wide", "0-0", "0-2", "0-3", "1-0", "1-2", "1-3"}
    assert run()["analyzed"] == 0
    groups = c.get("/api/photos/report?batch=activity").json()["person_picks"]
    assert {g["primary"]["id"] for g in groups} == {"0-2", "1-2", "wide"}
    assert len(visited) == 7


def test_vlm_fields_are_optional_and_typed():
    from app.services.vlm_advisor import _normalize_review
    old = {"publish_tier": "pick", "aesthetic_score": 85}
    legacy = _normalize_review(old)
    assert legacy["aesthetic_score"] == 85 and "mouth_natural" not in legacy
    assert _normalize_review(dict(old, has_gesture="false", ppt_clean=None)) == legacy
    modern = _normalize_review(dict(old, has_gesture=True, mouth_natural=True, ppt_clean=True))
    assert modern["aesthetic_score"] == 92 and modern["publish_tier"] == "hero"
    assert _normalize_review(dict(old, mouth_natural=False))["aesthetic_score"] < 85
    assert _normalize_review(dict(old, publish_tier="filtered", has_gesture=True))["publish_tier"] == "filtered"

def test_crowd_uses_total_count_and_global_metrics():
    from app.services.selection import classify_photo

    front = subject(w=.0379, ear=.05, yaw=70, pitch=60, mouth_skew=19)
    assert classify_photo([front], total_faces=8) == ("crowd", [])
    assert classify_photo([front] * 4)[0] == "crowd"
    assert classify_photo([front] * 3)[0] == "group"
    assert classify_photo([subject(w=.055)], 8)[0] == "person"
    assert classify_photo([subject(is_background=True)] * 24)[0] == "crowd"
    facts = evaluate(128, .01, .01, 160, [front], total_faces=35, face_median=15, gesture_score=.8)
    assert not facts.filter_categories and facts.face_sharpness is None and facts.min_ear is None
    assert facts.gesture_score == 0 and facts.mouth_state == ""
    bad = evaluate(210, 0, .1, 12, [front], total_faces=35)
    assert set(bad.filter_categories) == {"blurry", "exposure_bad"}
    # Bright screens and windows in otherwise well exposed, detailed panoramas.
    for total in (1, 24):
        assert not evaluate(179, 0, .1256, 1001, [], total_faces=total).filter_categories
        for luma, dark, white, sharp in [(210, 0, .11, 1001), (145, 0, .34, 1001),
                                          (148, .19, 0, 1001), (145, 0, .12, 60)]:
            assert "exposure_bad" in evaluate(luma, dark, white, sharp, [], total_faces=total).filter_categories
    assert "exposure_bad" in evaluate(179, 0, .12, 1001, []).filter_categories


@pytest.mark.parametrize("metrics", [dict(det_score=.62), dict(yaw=-78.6), dict(y=.728, sharpness=45)])
def test_tiny_observer_does_not_create_portrait(metrics):
    from app.services.selection import classify_photo

    observer = subject(w=.0285, **metrics)
    assert classify_photo([observer], 3) == ("wide", [])
    assert classify_photo([subject(w=.0285, det_score=0)], 3)[0] == "person"
    assert classify_photo([subject(w=.035, **metrics)], 3)[0] == "person"


def test_bokeh_and_clipped_faces_do_not_penalize_main_subject():
    from app.config import AppSettings
    from app.services.selection import subject_faces

    main = subject(sharpness=591.8, w=.1194, salience_score=.8)
    blurred = subject(w=.0934, sharpness=59.6, pitch=40, yaw=69, ear=.08, salience_score=.95)
    edge = subject(x=0, w=.13, sharpness=374, ear=.07, mouth_pucker=.8, salience_score=.99)
    faces = [edge, blurred, subject(w=.07, sharpness=18, ear=.05), main]
    assert subject_faces(faces) == [main]
    assert evaluate(125, 0, 0, 80, faces) == evaluate(125, 0, 0, 80, [main])
    assert evaluate(125, 0, 0, 80, faces, lip_gap=0).mouth_state == "speaking"
    assert subject_faces([edge]) == [edge]
    assert edge in subject_faces([edge, subject(w=.04)])
    assert len(subject_faces([main, subject(w=.09, sharpness=95)])) == 2
    assert fe.foreground_face(.0934, .1194, 59.6, .9, 0, AppSettings())
    assert not fe.foreground_face(.0934, .1194, 59.6, .9, 0, AppSettings(), max_sharpness=591.8)
    assert fe.foreground_face(.09, .12, 95, .9, 0, AppSettings(), max_sharpness=626)


@pytest.mark.parametrize("score,yaw,bg", [(.62, 4, True), (.68, 45, True), (.68, 6, False), (.92, 78, True), (.93, 3, False)])
def test_distant_face_fallback(tmp_path, monkeypatch, score, yaw, bg):
    from app.config import AppSettings

    engine = object.__new__(fe.FaceEngine)
    engine.backend_name = "fixture"
    engine._lock = threading.Lock()
    engine._det_sess = engine._rec_sess = engine._sface = None
    box = np.array([20, 20, 34, 34])
    monkeypatch.setattr(engine, "_detect_fallback", lambda _: [(box, score, fe.ARCFACE_DST)])
    monkeypatch.setattr(engine, "_extract_landmarks_106", lambda *_: None)
    monkeypatch.setattr(fe, "_estimate_pose_from_106", lambda *_: (yaw, 0))
    monkeypatch.setattr(fe, "save_webp", lambda *a, **k: None)
    img = np.random.default_rng(7).integers(0, 255, (1000, 1000, 3), np.uint8)
    result = engine.detect_and_analyze(img, "test", tmp_path, AppSettings())
    assert result[0]["is_background"] is bg


def test_existing_library_exclusive_groups_and_recull(studio):
    from app.services.selection import batch_groups, attach_scores, shortlist

    c, db = studio
    name = db.get_or_create_person("王老师")["id"]
    main = subject(w=.12, sharpness=590, person_id=name)
    small = subject(w=.037, pitch=38, ear=.03, person_id=name)
    bg = subject(is_background=True, w=.02, ear=.06)
    blurred = subject(w=.09, sharpness=59, ear=.03, yaw=68)
    frames = {
        "portrait": [main, blurred, subject(x=0, ear=.05)],
        "hall": [subject(w=.0285, y=.728, det_score=.62, yaw=78.6), bg, bg],
        "stand": [small] + [bg]*7,
        "far": [bg]*24,
    }
    for n in (2, 3, 4, 5):
        frames[f"group{n}"] = [main] + [subject(x=.2, w=.085, sharpness=130)]*(n-1) + [bg]*6
    for k in range(5):
        frames[f"crowd{k}"] = [small]*13 + [bg]*21
    for i, (key, faces) in enumerate(frames.items()):
        # Same second and hash across different types must not merge their bursts.
        second = i if key.startswith("crowd") else 0
        db.upsert_photo(dict(id=key, file_name=key+".jpg", batch_name="test", created_at="2026",
                             captured_at=f"2026-05-11T12:00:{second:02d}", dhash="18",
                             facts_json=json.dumps(dict(global_sharpness=140, face_median=120, luma=130,
                                                        filter_categories=["eyes_closed"], rank_score=55))))
        db.insert_faces(key, [dict(f, id=f"{key}-{j}") for j, f in enumerate(faces)])
    counts = db.get_face_counts([f"empty-{i}" for i in range(901)] + list(frames))
    assert counts["crowd0"] == 34 and counts["stand"] == 8 and counts["far"] == 24
    assert db.get_face_counts([]) == {}
    rows = db.fetchall("SELECT * FROM photos")
    fmap = db.get_faces_for_photos(list(frames), analysis=True)
    for r in rows:
        attach_scores(r)
    groups = batch_groups(rows, fmap, db=db)
    assert sorted(g.kind for g in groups) == ["crowd", "group", "person", "wide"]
    assert sum(len(g.rows) for g in groups) == len(frames)
    assert {g.kind: len(g.rows) for g in groups} == {"crowd":7, "group":4, "wide":1, "person":1}
    assert next(g for g in groups if g.kind == "person").label == "王老师"
    def report():
        return c.get("/api/photos/report?batch=test").raise_for_status().json()["person_picks"]
    assert {g["label"] for g in report()} == {"会场全景", "观众席全景", "多人合影", "王老师"}
    c.post("/api/photos/re-cull").raise_for_status()
    picks = report()
    assert len(picks) == 4
    for g in picks:
        assert not g["primary"]["ai_filtered"]
        if g["kind"] != "person":
            assert g["label"] in g["reasons"]
    assert len({g["primary"]["burst_group_id"] for g in picks}) == 4
    stored = db.fetchall("SELECT * FROM photos")
    for row in stored:
        facts = json.loads(row["facts_json"])
        assert not facts["filter_categories"]
        if row["id"] == "portrait":
            assert facts["face_sharpness"] == 590
        attach_scores(row)
    groups = batch_groups(stored, fmap, face_counts=counts)
    crowd = next(g for g in groups if g.kind == "crowd")
    assert len(shortlist(crowd)) == 4 and len(shortlist(crowd, for_vlm=True)) == 3
    assert len({r["captured_at"] for r in shortlist(crowd, for_vlm=True)}) == 3

def test_vlm_routes_crowd_and_hall_independently(studio, monkeypatch):
    from app.config import config_manager
    from app.models import JobState
    from app.routers import photos
    from app.services.selection import panorama_review

    c, db = studio
    for key, n in (("hall", 1), ("crowd", 24)):
        db.upsert_photo(dict(id=key, file_name=key+".jpg", batch_name="b", created_at="2026",
                             captured_at="2026-01-01T12:00:00", dhash="18"))
        db.insert_faces(key, [subject(id=f"{key}-{i}", is_background=True, w=.019)
                              for i in range(n)])
    c.post("/api/photos/re-cull").raise_for_status()
    config_manager.settings.vlm_enabled = True
    monkeypatch.setattr(photos, "resolve_source_path", lambda *args: None)
    monkeypatch.setattr(photos, "decode_image_bgr", lambda *a, **kw: np.zeros((80, 80, 3), np.uint8))
    contexts = []

    def analyze(*args, local_context):
        contexts.append(local_context)
        return dict(event_segment="活动现场", aesthetic_score=80, publish_tier="filtered",
                    ai_comment="低头", issues=["head_down", "eyes_closed"])

    monkeypatch.setattr(photos, "analyze_photo_with_vlm", analyze)
    job = JobState(id="test", kind="test", status="running", message="")
    assert photos._run_vlm_for_batch("b", True, job, threading.Event())["analyzed"] == 2
    assert any("会场全景" in ctx for ctx in contexts) and any("观众席全景" in ctx for ctx in contexts)
    assert all(not json.loads(row["vlm_json"])["issues"] for row in db.fetchall("SELECT vlm_json FROM photos"))
    review = dict(issues=["eyes_closed", "blurry"], publish_tier="filtered")
    assert panorama_review(review, "crowd") == dict(issues=["blurry"], publish_tier="filtered")
    assert panorama_review(review, "group") == review
