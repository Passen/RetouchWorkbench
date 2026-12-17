"""Transient, batch-scoped identities shared by culling, editorial review and VLM routing."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import blake2b
import json

import numpy as np

from ..database import Database, blob_to_vec
from .face_learning import cluster_unknowns
from .library import dhash_distance


@dataclass
class PickGroup:
    group_id: str
    batch: str
    label: str
    kind: str
    rows: list[dict] = field(default_factory=list)
    faces: dict[str, dict] = field(default_factory=dict)

    def add(self, row, face=None):
        if face is not None:
            if row["id"] in self.faces:
                return
            self.faces[row["id"]] = face
        self.rows.append(row)

    def calibrate_eyes(self):
        readings = [f["ear"] for f in self.faces.values() if f.get("ear") is not None
                    and f.get("sharpness", 0) >= 35 and abs(f.get("yaw") or 0) < 52]
        if len(readings) >= 3:
            ref = round(float(np.clip(np.percentile(readings, 80), .16, .40)), 4)
            for face in self.faces.values():
                face["ear_reference"] = ref


def _labels(matrix: np.ndarray, distance: float, db: Database | None):
    # Exact cache key includes vector bytes, order, dimensions and cutoff. No faces retained.
    if db is None or len(matrix) < 32:
        return cluster_unknowns(matrix, distance)
    key = (matrix.shape, distance, blake2b(matrix, digest_size=16).digest())
    with db._lock:
        found = db.cluster_labels.get(key)
    if found is None:
        found = cluster_unknowns(matrix, distance)
        with db._lock:
            if len(db.cluster_labels) >= 24:
                db.cluster_labels.pop(next(iter(db.cluster_labels)))
            db.cluster_labels[key] = found
    return found


SCENE_LABELS = {"wide": "会场全景", "crowd": "观众席全景", "group": "多人合影"}
EXPRESSION_ISSUES = {"head_down", "mouth_bad", "eyes_closed", "side_face"}


def _size(face: dict) -> float:
    # Legacy metrics-only callers supplied no rectangle.
    return min(face.get("w", 1.), face.get("h", 1.))


def _on_edge(f: dict) -> bool:
    return (("x" in f and (f["x"] <= .003 or f["x"] + f["w"] >= .997))
            or ("y" in f and (f["y"] <= .003 or f["y"] + f["h"] >= .997)))


def is_defocused(size: float, largest: float, sharp: float, max_sharpness: float) -> bool:
    """Relative focus test shared by new detections and old stored observations."""
    return max_sharpness >= 100 and (
        (sharp < 35 and sharp < max_sharpness * .25)
        or (largest >= .08 and sharp < 80 and sharp < max_sharpness * .14 and size < largest * .85)
    )


def subject_faces(faces: Sequence[dict]) -> list[dict]:
    """Return potential subjects in input order without altering face records."""
    candidates = []
    for f in faces:
        if f.get("is_background"):
            continue
        size = _size(f)
        if size < .024:
            continue
        if size < .035 and (0 < (f.get("det_score") or 0) < .72 or abs(f.get("yaw") or 0) > 65
                            or (f.get("y", 0) > .70 and (f.get("sharpness") or 0) < 60)):
            continue
        candidates.append(f)
    if len(candidates) < 2:
        return candidates
    largest = max(map(_size, candidates))
    sharpest = max(f.get("sharpness") or 0 for f in candidates)
    has_center = any(_size(f) >= .75 * largest and (f.get("sharpness") or 0) >= 80 and not _on_edge(f)
                     for f in candidates)
    kept = [f for f in candidates if not (has_center and _on_edge(f))
            and not is_defocused(_size(f), largest, f.get("sharpness") or 0, sharpest)]
    return kept or [max(candidates, key=lambda f: (f.get("sharpness") or 0, _size(f)))]


def classify_photo(faces: Sequence[dict], total_faces: int = 0) -> tuple[str, list[dict]]:
    """Classify before identity matching. Audience faces never vote on expression or pose."""
    fg = [f for f in faces if not f.get("is_background")]
    largest = max(map(_size, fg), default=0.)
    if (max(total_faces, len(faces)) >= 8 and largest < .055) or (len(fg) >= 4 and largest < .045):
        return "crowd", []
    subjects = subject_faces(fg)
    if not subjects:
        return "wide", []
    return ("person" if len(subjects) == 1 else "group"), subjects


def selection_face_counts(db: Database, rows: list[dict], fmap: dict) -> dict[str, int]:
    # Counts can change the decision only in distant shots. No extra SQL for close-ups.
    ids = [p["id"] for p in rows if not any(not f.get("is_background") and _size(f) >= .055
                                             for f in fmap.get(p["id"], ()))]
    return db.get_face_counts(ids) if ids else {}


def batch_groups(rows: list[dict], fmap: dict, distance: float = .42, *, db: Database | None = None,
                 face_counts: dict[str, int] | None = None) -> list[PickGroup]:
    """Match single subjects only within a shoot. Each photo belongs to exactly one group."""
    if face_counts is None:
        face_counts = selection_face_counts(db, rows, fmap) if db is not None else {}
    by_batch = defaultdict(list)
    for row in rows:
        by_batch[row["batch_name"]].append(row)
    output = []
    for batch, items in by_batch.items():
        items.sort(key=lambda p: (p["captured_at"], p["file_name"], p["id"]))
        unknown = defaultdict(list)
        portraits = {}
        identities = {}
        for row in items:
            pid = row["id"]
            kind, subjects = classify_photo(fmap.get(pid, ()), face_counts.get(pid, 0))
            row["_selection_kind"] = kind
            if kind != "person":
                identities[pid] = kind
                continue
            f = portraits[pid] = subjects[0]
            if f.get("person_id"):
                identities[pid] = "named:" + f["person_id"]
                continue
            vector = blob_to_vec(f.get("embedding"), f.get("embedding_dim", 0))
            if vector is not None and 1.e-6 < np.linalg.norm(vector) < np.inf:
                unknown[len(vector)].append((pid, vector))
            else:
                identities[pid] = "cluster:" + str(f.get("cluster_id") or "unknown")
        for samples in unknown.values():
            labels = _labels(np.stack([vec for _, vec in samples]), distance, db)
            keys = {}
            for (pid, _), cluster in zip(samples, labels):
                identities[pid] = keys.setdefault(int(cluster), "unknown:" + portraits[pid]["id"])

        groups = {}
        index = 0
        for row in items:
            pid = row["id"]
            key = identities[pid]
            face = portraits.get(pid)
            if key not in groups:
                gid = blake2b((batch + "\0" + key).encode(), digest_size=10).hexdigest()
                if face is None:
                    groups[key] = PickGroup(gid, batch, SCENE_LABELS[key], key)
                else:
                    label = face.get("person_name")
                    if not label:
                        index += 1
                        label = f"人物 {index}"
                    groups[key] = PickGroup(gid, batch, label, "person")
            groups[key].add(row, face)
        for group in groups.values():
            group.calibrate_eyes()
            output.append(group)
    return output


def panorama_review(model: dict, kind: str | None) -> dict:
    """Individual expressions are not grounds to reject a panoramic view."""
    if kind not in ("wide", "crowd") or not model.get("issues"):
        return model
    issues = [i for i in model["issues"] if i not in EXPRESSION_ISSUES]
    if len(issues) == len(model["issues"]):
        return model
    review = {**model, "issues": issues}
    if not issues and model.get("publish_tier") == "filtered":
        review.update(publish_tier="backup", ai_comment="全景按整体画面评价")
    return review


def attach_scores(row: dict, cull_weights: dict[str, float] | None = None):
    try:
        facts = json.loads(row.get("facts_json") or "{}")
    except ValueError:
        facts = {}
    model = json.loads(row.get("vlm_json") or "{}") if row.get("vlm_analyzed") else {}
    local = list(dict.fromkeys(c for c in facts.get("filter_categories", []) if c != "burst_dup"))
    if row.get("vlm_analyzed") and not model:
        model = {"issues": [c for c in json.loads(row["filter_categories_json"] or "[]")
                            if c not in local and c != "burst_dup"], "publish_tier": row["publish_tier"]}
    model = panorama_review(model, row.get("_selection_kind"))
    row["_facts"], row["_model"] = facts, model
    row["_issues"] = list(dict.fromkeys(local + model.get("issues", [])))
    taste_bonus = 0.0
    if cull_weights:
        from .taste_learning import score_cull_adjustment
        taste_bonus = score_cull_adjustment(facts, row, cull_weights)
    row["_taste_bonus"] = taste_bonus
    row["_local"] = float(facts.get("rank_score", row["cull_score"])) + taste_bonus
    row["_quality"] = (.44 * row["_local"] + .56 * model["aesthetic_score"]
                       if "aesthetic_score" in model else row["_local"])


def rank_key(row: dict):
    # Human decisions take precedence. Preserve sub-point differences after rounding for UI.
    valid = not row["_issues"] and row["_model"].get("publish_tier") != "filtered"
    endorsed = row["_model"].get("publish_tier") in ("hero", "pick")
    return row["pick"] == "P", valid, row["stars"], endorsed, row["_quality"]


def same_moment(a: dict, b: dict) -> bool:
    return bool(a.get("captured_at") and a["captured_at"][:19] == b["captured_at"][:19]
                and dhash_distance(a["dhash"], b["dhash"]) <= 14)


def _nearby(a: dict, b: dict) -> bool:
    try:
        dt = datetime.fromisoformat(a["captured_at"]) - datetime.fromisoformat(b["captured_at"])
    except (TypeError, ValueError):
        return False
    return abs(dt.total_seconds()) <= 2 and dhash_distance(a["dhash"], b["dhash"]) <= 14


def _reviewable(p: dict) -> bool:
    # A borderline eyelid or mouth measurement can benefit from visual verification.
    facts = p["_facts"]
    issues = set(facts.get("filter_categories", []))
    if not issues:
        return True
    if issues == {"mouth_bad"}:
        return (facts.get("max_mouth_skew") or 0) < 15 and (facts.get("max_mouth_pucker") or 0) < .5
    if issues == {"eyes_closed"}:
        return (facts.get("min_ear") or 0) >= .13 and (facts.get("eye_openness") or 0) >= .60
    return False


def shortlist(group: PickGroup, *, for_vlm=False) -> list[dict]:
    """Select first, then apply 'only unanalyzed' at call site to bound repeated requests."""
    pool = [p for p in group.rows if p["pick"] != "X"]
    if for_vlm:
        pool = [p for p in pool if _reviewable(p)]
        pool.sort(key=lambda p: (p["pick"] == "P", not p["_facts"].get("filter_categories"),
                                 p["stars"], p["_local"]), reverse=True)
    else:
        pool.sort(key=rank_key, reverse=True)
        if group.kind != "person":
            # An old catalog may have only expression flags on every frame.
            # Never rescue genuine scene defects or a model rejection this way.
            clean = [p for p in pool if p["pick"] == "P" or
                     (not p["_issues"] and p["_model"].get("publish_tier") != "filtered")]
            if not clean:
                for p in pool:
                    if (set(p["_issues"]) <= EXPRESSION_ISSUES and not p["_model"].get("issues")
                            and p["_model"].get("publish_tier") != "filtered"):
                        clean.append(p)
                        break
            pool = clean
    limit = 4
    if for_vlm:
        limit = 3 + int(len(group.rows) >= 9) + int(len(group.rows) >= 18) if group.kind == "person" else 3
    chosen, nearby, repeats, flagged = [], [], [], []
    for row in pool:
        if any(same_moment(row, prev) for prev in chosen + nearby):
            repeats.append(row)
        elif chosen and (row["_facts"].get("filter_categories") if for_vlm else row["_issues"]):
            if not for_vlm or not any(same_moment(row, prev) for prev in flagged):
                flagged.append(row)
        elif any(_nearby(row, prev) for prev in chosen):
            nearby.append(row)
        else:
            chosen.append(row)
        if len(chosen) >= limit:
            break
    if for_vlm:
        return (chosen + nearby + flagged)[:limit]
    # Never hide the only alternatives from a short appearance.
    return (chosen + nearby + repeats + flagged)[:limit]


def vlm_candidates(groups: list[PickGroup], only_unanalyzed: bool) -> list[dict]:
    candidates = {}
    for group in groups:
        for row in shortlist(group, for_vlm=True):
            if not only_unanalyzed or not row.get("vlm_analyzed"):
                candidates[row["id"]] = row
    return list(candidates.values())


def reasons(row: dict, group: PickGroup) -> list[str]:
    facts, model = row["_facts"], row["_model"]
    tags = []
    if row["pick"] == "P":
        tags.append("已入选")
    elif row["_issues"] or model.get("publish_tier") == "filtered":
        tags.append("保底推荐 · 请复核")
    if group.kind in SCENE_LABELS:
        tags.append(SCENE_LABELS[group.kind])
    if group.kind == "person":
        if model.get("mouth_natural", facts.get("mouth_state") == "speaking"):
            tags.append("自然微张")
        if model.get("has_gesture", facts.get("gesture_score", 0) >= .45):
            tags.append("有手势")
    if model.get("ppt_clean"):
        tags.append("标题清晰")
    if group.kind in ("person", "group") and (facts.get("eye_openness") or 0) >= .92:
        tags.append("眼神自然")
    if group.kind in ("person", "group") and (facts.get("face_sharpness") or 0) > 65:
        tags.append("人脸清晰")
    if float(row.get("_taste_bonus") or 0.0) >= 2.2:
        tags.append("符合个人偏好")
    return tags[:3] or ["组内优选"]
