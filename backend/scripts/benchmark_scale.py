"""Reproducible offline 1,000-photo / 1,500-face benchmark. No original files or models."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np


def measure(folder: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cfg = folder / "local.json"
    cfg.write_text(json.dumps(dict(library_dir=str(folder / "db"), vlm_enabled=False)))
    os.environ["RETOUCH_CONFIG"] = str(cfg)
    from app.config import config_manager
    from app.runtime import runtime
    from app.models import Recipe
    from app.routers.photos import get_editorial_report, _same_group_peers
    from app.services.selection import batch_groups
    from app.services.culling import recompute_burst_groups
    from app.services.face_learning import ActiveFaceLearner
    from sklearn.cluster import AgglomerativeClustering  # exclude cold import
    from sklearn.linear_model import LogisticRegression

    if runtime.library_dir != folder / "db":
        raise RuntimeError("not isolated")
    db = runtime.db
    rng = np.random.default_rng(37)
    centers = np.eye(36, 512, dtype=np.float32)
    counts = [0]*36
    recipe = Recipe(process=3).model_dump_json()
    batch = "synthetic"
    timings = {}
    statements = []
    def timed(key, fn):
        statements.clear()
        start = perf_counter()
        result = fn()
        timings[key] = [round((perf_counter()-start)*1000, 1), len(statements)]
        return result

    try:
        for p in range(12):
            db.execute("INSERT INTO persons(id,name,created_at) VALUES(?,?,?)", (str(p), f"P{p}", "2026"))
        for i in range(1000):
            faces = []
            for j in range(1 + (i//5)%2):
                p = (i//5 + 7*j) % 36
                manual = p < 12 and counts[p] < 3
                counts[p] += 1
                faces.append(dict(id=f"{i}-{j}", x=.25+.4*j, y=.3, w=.08, h=.14,
                                  ear=.25, sharpness=90, salience_score=.8, det_score=.98,
                                  landmarks_106=[[.3,.4]]*106,
                                  embedding=centers[p] + rng.normal(0,.009,512).astype(np.float32),
                                  person_id=str(p) if manual else None,
                                  assignment_source="manual" if manual else "unassigned"))
            db.upsert_photo(dict(id=str(i), file_name=f"image-{i:04}.jpg", batch_name=batch,
                                 captured_at=f"2026-01-01T10:{i//60:02}:{i%60:02}", created_at="2026",
                                 cull_score=70+i%8, recipe_json=recipe, auto_recipe_json=recipe,
                                 facts_json=json.dumps({"rank_score":70+i%8, "eye_openness":.95})))
            db.insert_faces(str(i), faces)
        db._conn.set_trace_callback(lambda sql: statements.append(1) if sql.lstrip().upper().startswith(("SELECT","WITH")) else None)
        stats = timed("classify", ActiveFaceLearner(db, config_manager.settings).retrain_and_reclassify)
        assert stats["total_fg_faces"] == 1500
        rows = db.fetchall("SELECT * FROM visible_photos ORDER BY file_name")
        faces = db.get_faces_for_photos([p["id"] for p in rows], analysis=True)
        groups = timed("groups", lambda: batch_groups(rows, faces, db=db))
        # The original fixture alternates five solo frames with five two-person frames.
        # Only even-numbered identities ever appear alone. Keep the input seed unchanged.
        assert len(groups) == 19, len(groups)
        assert sum(g.kind == "person" for g in groups) == 18
        assert sum(len(g.rows) for g in groups) == len(rows)
        members = {p["id"]: g.kind for g in groups for p in g.rows}
        assert members == {p["id"]: ("group" if (int(p["id"])//5)%2 else "person") for p in rows}
        assert timings["groups"][1] == 0
        run = lambda: recompute_burst_groups(db, batch)
        bursts = timed("bursts", run)
        state = lambda: db.fetchall("SELECT id,is_burst_best,ai_filtered,publish_tier FROM photos ORDER BY id")
        first = state()
        assert sum(p["is_burst_best"] for p in first) == bursts == 200
        row = db.fetchone("SELECT * FROM photos WHERE id='7'")
        peers = timed("peers", lambda: _same_group_peers(db, row))
        assert peers and all(p["id"] != "7" for p in peers)
        report = timed("report", lambda: get_editorial_report(batch))
        assert report["summary"]["total"] == 1000 and len(report["person_picks"]) == len(groups)
        assert timed("repeat_bursts", run) == bursts and first == state()
        assert report == timed("repeat_report", lambda: get_editorial_report(batch))
        assert not list((db.library_dir / "originals").iterdir())
        assert all(timings[key][1] <= 5 for key in ("bursts", "report", "repeat_bursts", "repeat_report"))
        print("1000 photos, 1500 faces, 19 groups (18 solo + 1 group), 200 bursts. Checks passed.")
        print("Selection checksum", hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest())
        print("Elapsed ms / read statements", timings)
        print("Reclassification", stats)
        return timings
    finally:
        db.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rw-scale-") as tmp:
        measure(Path(tmp))
