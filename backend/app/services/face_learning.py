from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ..config import AppSettings
from ..database import Database, blob_to_vec

# Preload scikit-learn / SciPy OpenBLAS on the main thread so background import/retrain
# workers never hit a Windows DLL loader deadlock inside scipy.special._ufuncs.
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-6)


def cluster_unknowns(vectors: np.ndarray, distance: float) -> np.ndarray:
    """Exact average linkage for small pools, bounded blocks plus centroid matching for large libraries."""

    def group(block: np.ndarray) -> np.ndarray:
        if len(block) == 1:
            return np.zeros(1, dtype=int)
        return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                       distance_threshold=distance).fit_predict(block)

    if len(vectors) <= 2048:
        return group(vectors)
    labels = np.empty(len(vectors), dtype=int)
    centers = np.empty_like(vectors)
    totals = np.zeros_like(vectors)
    count = 0
    for start in range(0, len(vectors), 512):
        block = vectors[start:start + 512]
        local = group(block)
        sums = np.zeros((int(local.max()) + 1, block.shape[1]), dtype=np.float32)
        np.add.at(sums, local, block)
        reps = _normalize_rows(sums)
        # Refuse ambiguous cross-block joins. Bound each temporary similarity matrix.
        mapping = np.empty(len(reps), dtype=int)
        prior = count
        # Match against a frozen snapshot. Two clusters that average linkage
        # explicitly separated in this block cannot both inherit the same ID.
        proposals = {}
        for offset in range(0, len(reps), 64):
            if not prior:
                break
            scores = reps[offset:offset + 64] @ centers[:prior].T
            for i, score in enumerate(scores, offset):
                match = int(score.argmax())
                best = score[match]
                if best < 1 - distance + .025 or (prior > 1 and best - np.partition(score, -2)[-2] < .06):
                    continue
                proposals.setdefault(match, []).append((best, i))
        mapping.fill(-1)
        for match, options in proposals.items():
            options.sort(reverse=True)
            if len(options) == 1 or options[0][0] - options[1][0] >= .06:
                mapping[options[0][1]] = match
        for i, match in enumerate(mapping):
            if match == -1:
                match = count
                mapping[i] = match
                count += 1
            totals[match] += sums[i]
            centers[match] = totals[match] / max(np.linalg.norm(totals[match]), 1e-6)
        labels[start:start + len(block)] = mapping[local]
    return labels


class ActiveFaceLearner:
    """
    Campus Active-Learning Face Recognition & Clustering Engine:
      1. Multi-Prototype modeling per known person (up to 5 representative prototypes per person
         capturing frontal/side/glasses/indoor/outdoor variations).
      2. Hard-Negative feedback learning: when the user rejects a face from Person A, that
         face is recorded as a hard negative -> raises Person A's rejection margin AND trains
         a fast L2-regularized LogisticRegression classifier when >= 2 persons are known.
      3. Three-tier confidence routing for all unconfirmed foreground faces:
         - High confidence  -> auto-assigned (`assignment_source = 'auto'`)
         - Medium confidence -> pending review queue (`assignment_source = 'suggested'`)
         - Low confidence   -> unnamed pool clustered via cosine AgglomerativeClustering
    """

    def __init__(self, db: Database, settings: AppSettings) -> None:
        self.db = db
        self.settings = settings

    def retrain_and_reclassify(self) -> dict[str, Any]:
        persons = self.db.fetchall("SELECT id, name, threshold_override FROM persons")
        person_map = {p["id"]: p for p in persons}

        rows = self.db.fetchall(
            """
            SELECT id, photo_id, embedding, embedding_dim, person_id, assignment_source, is_background,
                   det_score, sharpness, yaw, pitch, w, h, suggested_person_id, cluster_id, confidence
            FROM faces
            WHERE is_background=0 AND embedding IS NOT NULL AND embedding_dim > 0
              AND photo_id IN (SELECT id FROM visible_photos)
            ORDER BY rowid
            """
        )
        if not rows:
            return {
                "persons": len(persons),
                "total_fg_faces": 0,
                "auto_assigned": 0,
                "suggested": 0,
                "unassigned_clusters": 0,
                "classifier_active": False,
            }

        # Filter to dominant embedding dimension (512 for buffalo_l, 128 for fallback)
        dim_counts: dict[int, int] = defaultdict(int)
        for r in rows:
            dim_counts[int(r["embedding_dim"])] += 1
        main_dim = max(dim_counts, key=lambda d: dim_counts[d])

        face_vecs: dict[str, np.ndarray] = {}
        manual_by_person: dict[str, list[np.ndarray]] = defaultdict(list)
        all_fg_rows: list[dict[str, Any]] = []

        for r in rows:
            if int(r["embedding_dim"]) != main_dim:
                continue
            vec = blob_to_vec(r["embedding"], main_dim)
            if vec is None:
                continue
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm < 1e-6:
                continue
            vec = vec / norm
            face_vecs[r["id"]] = vec
            all_fg_rows.append(r)
            if r["person_id"] and r["assignment_source"] == "manual" and r["person_id"] in person_map:
                manual_by_person[r["person_id"]].append(vec)

        # Load human feedback (confirmed positives & hard negatives)
        fb_rows = self.db.fetchall("SELECT face_id, person_id, feedback_type FROM face_feedback")
        rejected_pairs: set[tuple[str, str]] = set()
        rejected_vecs_by_person: dict[str, list[np.ndarray]] = defaultdict(list)
        for fb in fb_rows:
            fid, pid, ftype = fb["face_id"], fb["person_id"], fb["feedback_type"]
            if pid not in person_map:
                continue
            if ftype == "rejected":
                rejected_pairs.add((fid, pid))
                if fid in face_vecs:
                    rejected_vecs_by_person[pid].append(face_vecs[fid])
            # Current manual assignments are already included exactly once above.
            # Historical confirmations must not duplicate samples or revive old labels.

        # Build multi-prototypes & adaptive thresholds per known person
        prototypes: dict[str, np.ndarray] = {}
        person_auto_thresh: dict[str, float] = {}
        base_auto = float(self.settings.face_auto_threshold)
        base_suggest = float(self.settings.face_suggest_threshold)

        train_X: list[np.ndarray] = []
        train_y: list[str] = []

        for pid, vecs in manual_by_person.items():
            if not vecs:
                continue
            mat = _normalize_rows(np.vstack(vecs))
            n_samples = mat.shape[0]
            k = min(5, max(1, n_samples // 3))
            if k == 1 or n_samples < 4:
                proto = _normalize_rows(mat.mean(axis=0, keepdims=True))
            else:
                km = KMeans(n_clusters=k, n_init=5, random_state=42)
                km.fit(mat)
                proto = _normalize_rows(km.cluster_centers_.astype(np.float32))
            prototypes[pid] = proto

            for v in mat:
                train_X.append(v)
                train_y.append(pid)

            # Adaptive threshold from user override + hard-negative boundary tightening
            override = person_map[pid].get("threshold_override")
            thresh = float(override) if override is not None else base_auto
            neg_vecs = rejected_vecs_by_person.get(pid, [])
            if neg_vecs:
                neg_mat = _normalize_rows(np.vstack(neg_vecs))
                neg_sims = neg_mat @ proto.T
                max_neg_sim = float(np.max(neg_sims))
                # Push auto-threshold safely above hardest rejected lookalike
                thresh = max(thresh, min(0.84, max_neg_sim + 0.055))
            person_auto_thresh[pid] = thresh

        # Train fast regularized linear classifier when >= 2 known persons have samples
        clf: LogisticRegression | None = None
        clf_classes: list[str] = []
        unique_persons = sorted(set(train_y))
        if len(unique_persons) >= 2 and len(train_X) >= 4:
            X_arr = np.vstack(train_X)
            clf = LogisticRegression(C=2.5, max_iter=300, class_weight="balanced")
            clf.fit(X_arr, train_y)
            clf_classes = list(clf.classes_)

        # Classify every non-manual foreground face
        auto_count = 0
        suggested_count = 0
        unassigned_ids: list[str] = []
        unassigned_vecs: list[np.ndarray] = []
        updates: list[tuple[Any, ...]] = []

        known_pids = list(prototypes.keys())
        positions = {pid: j for j, pid in enumerate(known_pids)}
        forbidden = defaultdict(list)
        for fid, pid in rejected_pairs:
            if pid in positions:
                forbidden[fid].append(positions[pid])
        manual = {(r["photo_id"], r["person_id"]) for r in rows if r["assignment_source"] == "manual"}
        conflicts = defaultdict(list)
        candidates = [r for r in all_fg_rows
                      if r["assignment_source"] != "manual" or r["person_id"] not in person_map]

        def classify_blocks():
            if not known_pids:
                for row in candidates:
                    yield row, [], 0.0
                return
            # One classifier call per block. Keep the same manual exclusions, decision
            # margins and stable tie order as the original per-face path.
            matrix = np.vstack(list(prototypes.values()))
            starts = np.cumsum([0] + [len(prototypes[p]) for p in known_pids[:-1]])
            columns = [clf_classes.index(p) for p in known_pids] if clf is not None else []
            negatives = [(i, np.vstack(rejected_vecs_by_person[p])) for i, p in enumerate(known_pids)
                         if rejected_vecs_by_person.get(p)]
            for start in range(0, len(candidates), 128):
                block = candidates[start:start+128]
                vecs = np.stack([face_vecs[row["id"]] for row in block])
                similarity = np.maximum.reduceat(vecs @ matrix.T, starts, axis=1).astype(np.float64)
                scores = similarity.copy()
                if clf is not None:
                    scores = .72 * scores + .28 * clf.predict_proba(vecs)[:, columns]
                for col, neg in negatives:
                    scores[:, col] -= .65 * np.maximum(0., (vecs @ neg.T).max(axis=1) - .70)
                np.maximum(scores, 0., out=scores)
                for i, row in enumerate(block):
                    for col in forbidden.get(row["id"], ()):
                        similarity[i, col] = scores[i, col] = -np.inf
                # Only the winner and runner-up are needed. argmax takes the
                # first tied class, as did the previous stable full Python sort.
                idx = np.arange(len(block))
                winners = scores.argmax(axis=1)
                best = scores[idx, winners]
                proto = similarity[idx, winners]
                scores[idx, winners] = similarity[idx, winners] = -np.inf
                runners = scores.argmax(axis=1)
                others = similarity.max(axis=1)
                for i, row in enumerate(block):
                    j, k = winners[i], runners[i]
                    ranked = []
                    if np.isfinite(best[i]):
                        ranked.append((known_pids[j], float(best[i]), float(proto[i])))
                        if np.isfinite(scores[i,k]):
                            ranked.append((known_pids[k], float(scores[i,k]), float(similarity[i,k])))
                    yield row, ranked, float(others[i])

        for r, scored, next_proto in classify_blocks():
            fid = r["id"]
            vec = face_vecs[fid]
            if not scored:
                unassigned_ids.append(fid)
                unassigned_vecs.append(vec)
                continue

            best_pid, best_score, best_proto = scored[0]
            second_score = scored[1][1] if len(scored) > 1 else 0.0
            margin = best_score - second_score
            req_auto = person_auto_thresh.get(best_pid, base_auto)

            # Unreliable crops can be suggested, but cannot silently become searchable labels.
            weak_crop = (
                0 < (r["sharpness"] or 0) < 26
                or 0 < (r["det_score"] or 0) < .66
                or abs(r["yaw"] or 0) > 48
                or min(r["w"], r["h"]) < .025
            )
            if not weak_crop and best_proto >= req_auto and best_score >= req_auto - 0.03 and margin >= 0.075:
                updates.append((best_pid, None, None, "auto", round(best_score, 4), fid))
                auto_count += 1
            elif best_proto >= base_suggest or best_score >= base_suggest:
                updates.append((None, best_pid, None, "suggested", round(best_score, 4), fid))
                suggested_count += 1
            else:
                unassigned_ids.append(fid)
                unassigned_vecs.append(vec)

        # A manual tag wins over lookalikes in the same photo. If two automatic
        # matches are too close to call, leave both for a person to confirm.
        for pair, matches in conflicts.items():
            if pair not in manual and len(matches) == 1:
                continue
            matches.sort(reverse=True)
            for score, i in matches:
                if pair not in manual and score - matches[1][0] >= .075:
                    continue
                pid, _, _, _, confidence, fid = updates[i]
                updates[i] = (None, pid, None, "suggested", confidence, fid)
                suggested_count += 1
                auto_count -= 1

        # Unsupervised clustering of remaining unknown faces
        cluster_count = 0
        if unassigned_ids:
            if len(unassigned_ids) == 1:
                updates.append((None, None, 1, "unassigned", 0.0, unassigned_ids[0]))
                cluster_count = 1
            else:
                umat = _normalize_rows(np.vstack(unassigned_vecs))
                raw_labels = cluster_unknowns(umat, float(self.settings.face_cluster_eps))
                # Sort cluster IDs descending by size so largest unnamed people appear first!
                counts = defaultdict(int)
                for lbl in raw_labels:
                    counts[int(lbl)] += 1
                sorted_lbls = sorted(counts.keys(), key=lambda c: (-counts[c], c))
                remap = {old: idx + 1 for idx, old in enumerate(sorted_lbls)}
                cluster_count = len(sorted_lbls)
                for fid, lbl in zip(unassigned_ids, raw_labels):
                    updates.append((None, None, remap[int(lbl)], "unassigned", 0.0, fid))

        previous = {r["id"]: (r["person_id"], r["suggested_person_id"], r["cluster_id"],
                              r["assignment_source"], r["confidence"]) for r in rows}
        updates = [item for item in updates if previous[item[-1]] != item[:-1]]
        with self.db._lock, self.db._conn:
            self.db._conn.executemany(
                """
                UPDATE faces
                SET person_id=?, suggested_person_id=?, cluster_id=?, assignment_source=?, confidence=?
                WHERE id=? AND is_background=0 AND assignment_source!='manual'
                """,
                updates,
            )
            self.db._conn.execute("""
                UPDATE persons SET cover_face_id=(
                    SELECT id FROM visible_faces
                    WHERE person_id=persons.id AND is_background=0 AND crop_rel_path!=''
                    ORDER BY CASE WHEN assignment_source='manual' THEN 0 ELSE 1 END, salience_score DESC
                    LIMIT 1
                )
            """)

        return {
            "persons": len(persons),
            "total_fg_faces": len(all_fg_rows),
            "auto_assigned": auto_count,
            "suggested": suggested_count,
            "unassigned_clusters": cluster_count,
            "classifier_active": clf is not None,
            "hard_negatives": len(rejected_pairs),
            "changed_faces": len(updates),
        }
