from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    jpg_rel_path TEXT DEFAULT '',
    raw_rel_path TEXT DEFAULT '',
    source_signature TEXT DEFAULT '',
    vlm_json TEXT DEFAULT '{}',
    thumb_rel_path TEXT DEFAULT '',
    edited_thumb_rel_path TEXT DEFAULT '',
    batch_name TEXT DEFAULT '',
    event_segment TEXT DEFAULT '活动现场',
    stage TEXT DEFAULT '',
    tags TEXT DEFAULT '',
    captured_at TEXT DEFAULT '',
    width INTEGER DEFAULT 0,
    height INTEGER DEFAULT 0,
    dhash TEXT DEFAULT '0',
    burst_group_id INTEGER DEFAULT 0,
    is_burst_best INTEGER DEFAULT 1,
    cull_score INTEGER DEFAULT 80,
    aesthetic_score INTEGER DEFAULT 75,
    publish_tier TEXT DEFAULT 'backup',
    ai_comment TEXT DEFAULT '',
    vlm_analyzed INTEGER DEFAULT 0,
    cull_flags_json TEXT DEFAULT '[]',
    ai_filtered INTEGER DEFAULT 0,
    filter_categories_json TEXT DEFAULT '[]',
    facts_json TEXT DEFAULT '{}',
    light_json TEXT DEFAULT '',
    pick TEXT DEFAULT '',
    stars INTEGER DEFAULT 0,
    reviewed INTEGER DEFAULT 0,
    manual INTEGER DEFAULT 0,
    exclude_from_learning INTEGER DEFAULT 0,
    scanned INTEGER DEFAULT 0,
    use_raw INTEGER DEFAULT 0,
    recipe_json TEXT DEFAULT '{}',
    auto_recipe_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photos_captured ON photos(captured_at);
CREATE INDEX IF NOT EXISTS idx_photos_batch ON photos(batch_name);
CREATE INDEX IF NOT EXISTS idx_photos_pick ON photos(pick);
CREATE INDEX IF NOT EXISTS idx_photos_burst ON photos(burst_group_id);

CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    role_tag TEXT DEFAULT '',
    cover_face_id TEXT,
    threshold_override REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
    id TEXT PRIMARY KEY,
    photo_id TEXT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL NOT NULL,
    y REAL NOT NULL,
    w REAL NOT NULL,
    h REAL NOT NULL,
    landmarks_json TEXT DEFAULT '[]',
    landmarks_106_json TEXT DEFAULT '[]',
    embedding BLOB,
    embedding_dim INTEGER DEFAULT 0,
    det_score REAL DEFAULT 0.0,
    sharpness REAL DEFAULT 0.0,
    salience_score REAL DEFAULT 0.0,
    ear REAL,
    mar REAL,
    mouth_pucker REAL,
    mouth_width_ratio REAL,
    mouth_skew REAL,
    yaw REAL,
    pitch REAL,
    is_background INTEGER DEFAULT 0,
    crop_rel_path TEXT DEFAULT '',
    person_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    suggested_person_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    cluster_id INTEGER,
    assignment_source TEXT DEFAULT 'unassigned',
    confidence REAL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_suggested ON faces(suggested_person_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_faces_bg ON faces(is_background);

CREATE TABLE IF NOT EXISTS face_feedback (
    id TEXT PRIMARY KEY,
    face_id TEXT NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    feedback_type TEXT NOT NULL CHECK(feedback_type IN ('confirmed', 'rejected')),
    created_at TEXT NOT NULL,
    UNIQUE(face_id, person_id, feedback_type)
);

CREATE INDEX IF NOT EXISTS idx_feedback_person ON face_feedback(person_id);
CREATE INDEX IF NOT EXISTS idx_feedback_face ON face_feedback(face_id);

CREATE TABLE IF NOT EXISTS edit_feedback (
    id TEXT PRIMARY KEY,
    photo_id TEXT DEFAULT '',
    source TEXT NOT NULL,
    scene TEXT NOT NULL,
    batch_name TEXT DEFAULT '',
    light_json TEXT NOT NULL,
    auto_recipe_json TEXT NOT NULL,
    final_recipe_json TEXT NOT NULL,
    delta_json TEXT NOT NULL,
    crop_used INTEGER DEFAULT 0,
    weight REAL NOT NULL DEFAULT 1.0,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edit_fb_scene ON edit_feedback(scene, active);
CREATE INDEX IF NOT EXISTS idx_edit_fb_photo ON edit_feedback(photo_id);

CREATE TABLE IF NOT EXISTS cull_feedback (
    id TEXT PRIMARY KEY,
    photo_id TEXT NOT NULL,
    loser_photo_id TEXT DEFAULT '',
    event_type TEXT NOT NULL,
    batch_name TEXT DEFAULT '',
    group_key TEXT DEFAULT '',
    features_json TEXT NOT NULL,
    loser_features_json TEXT DEFAULT '',
    label REAL NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cull_fb_loser ON cull_feedback(loser_photo_id, active);
CREATE INDEX IF NOT EXISTS idx_cull_fb_photo ON cull_feedback(photo_id, active);
CREATE INDEX IF NOT EXISTS idx_cull_fb_active ON cull_feedback(active, batch_name);

CREATE TABLE IF NOT EXISTS taste_models (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    scene TEXT NOT NULL DEFAULT 'all',
    version INTEGER NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    sample_count INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_taste_models_lookup ON taste_models(kind, scene, is_active, version);
"""


def add_search_filter(q: str, conds: list[str], params: list[Any]) -> None:
    if q.strip():
        tokens = [t for t in q.replace("+", " ").replace("、", " ").replace("，", " ").replace(",", " ").split() if t]
        for tok in tokens:
            like = "%" + tok.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
            conds.append(
                """(
                    p.file_name LIKE ? ESCAPE '!' OR p.batch_name LIKE ? ESCAPE '!' OR p.stage LIKE ? ESCAPE '!' OR p.tags LIKE ? ESCAPE '!'
                    OR p.captured_at LIKE ? ESCAPE '!'
                    OR p.id IN (
                        SELECT f.photo_id FROM faces f WHERE f.is_background=0 AND f.person_id IN (
                            SELECT pe.id FROM persons pe WHERE pe.name LIKE ? ESCAPE '!' OR pe.role_tag LIKE ? ESCAPE '!'
                        )
                    )
                )"""
            )
            params.extend([like, like, like, like, like, like, like])


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def vec_to_blob(vec: np.ndarray | None) -> tuple[bytes | None, int]:
    if vec is None or vec.size == 0:
        return None, 0
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return arr.tobytes(), int(arr.size)


def blob_to_vec(blob: bytes | None, dim: int) -> np.ndarray | None:
    if not blob or dim <= 0 or len(blob) != dim * 4:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


class Database:
    def __init__(self, library_dir: Path) -> None:
        self.library_dir = Path(library_dir)
        self.library_dir.mkdir(parents=True, exist_ok=True)
        (self.library_dir / "originals").mkdir(parents=True, exist_ok=True)
        (self.library_dir / "cache" / "thumbs").mkdir(parents=True, exist_ok=True)
        (self.library_dir / "cache" / "faces").mkdir(parents=True, exist_ok=True)
        self.db_path = self.library_dir / "library.db"
        self._lock = threading.RLock()
        # Serialize learning read/fit/publish cycles without blocking unrelated SQLite readers.
        self.taste_lock = threading.RLock()
        self.cluster_labels: dict[tuple, np.ndarray] = {}
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._ensure_migrations()
            self._conn.commit()

    def _ensure_migrations(self) -> None:
        """Safely add new columns to existing libraries created before v2.1."""
        photo_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(photos)").fetchall()}
        if "source_signature" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN source_signature TEXT DEFAULT ''")
        if "vlm_json" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN vlm_json TEXT DEFAULT '{}'")
        if "archived" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
        self._conn.execute("CREATE VIEW IF NOT EXISTS visible_photos AS SELECT * FROM photos WHERE archived=0")
        self._conn.execute("""CREATE VIEW IF NOT EXISTS visible_faces AS
            SELECT f.* FROM faces f JOIN visible_photos p ON p.id=f.photo_id""")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_paths ON photos(jpg_rel_path,raw_rel_path)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_raw_paths ON photos(raw_rel_path)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_person_bg_photo ON faces(person_id, is_background, photo_id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_photo_bg_person ON faces(photo_id, is_background, person_id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_face_stats ON faces(photo_id, is_background, person_id, assignment_source, cluster_id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_visible_ids ON photos(id) WHERE archived=0")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_bg_source_cluster ON faces(is_background, assignment_source, cluster_id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_archived_captured ON photos(archived, captured_at, file_name, id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_archived_batch ON photos(archived, batch_name, captured_at)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_archived_scanned ON photos(archived, scanned)")
        if "ai_filtered" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN ai_filtered INTEGER DEFAULT 0")
        if "filter_categories_json" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN filter_categories_json TEXT DEFAULT '[]'")
        if "edited_thumb_rel_path" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN edited_thumb_rel_path TEXT DEFAULT ''")
        if "event_segment" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN event_segment TEXT DEFAULT '活动现场'")
        if "aesthetic_score" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN aesthetic_score INTEGER DEFAULT 75")
        if "publish_tier" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN publish_tier TEXT DEFAULT 'backup'")
        if "ai_comment" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN ai_comment TEXT DEFAULT ''")
        if "vlm_analyzed" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN vlm_analyzed INTEGER DEFAULT 0")
        if "exclude_from_learning" not in photo_cols:
            self._conn.execute("ALTER TABLE photos ADD COLUMN exclude_from_learning INTEGER DEFAULT 0")
        face_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(faces)").fetchall()}
        if "mouth_pucker" not in face_cols:
            self._conn.execute("ALTER TABLE faces ADD COLUMN mouth_pucker REAL")
        if "mouth_width_ratio" not in face_cols:
            self._conn.execute("ALTER TABLE faces ADD COLUMN mouth_width_ratio REAL")
        if "mouth_skew" not in face_cols:
            self._conn.execute("ALTER TABLE faces ADD COLUMN mouth_skew REAL")
        if "landmarks_106_json" not in face_cols:
            self._conn.execute("ALTER TABLE faces ADD COLUMN landmarks_106_json TEXT DEFAULT '[]'")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def photo_exists(self, photo_id: str) -> bool:
        return self.fetchone("SELECT 1 FROM photos WHERE id=?", (photo_id,)) is not None

    def upsert_photo(self, record: dict[str, Any]) -> None:
        cols = [
            "id", "file_name", "jpg_rel_path", "raw_rel_path", "thumb_rel_path",
            "edited_thumb_rel_path", "batch_name", "event_segment", "stage", "tags", "source_signature",
            "captured_at", "width", "height", "dhash", "burst_group_id", "is_burst_best",
            "cull_score", "aesthetic_score", "publish_tier", "ai_comment", "vlm_analyzed",
            "cull_flags_json", "ai_filtered", "filter_categories_json",
            "facts_json", "light_json", "pick", "stars", "reviewed", "manual",
            "scanned", "use_raw", "recipe_json", "auto_recipe_json", "created_at"
        ]
        defaults = {
            "jpg_rel_path": "", "raw_rel_path": "", "thumb_rel_path": "",
            "edited_thumb_rel_path": "", "batch_name": "", "event_segment": "活动现场", "source_signature": "",
            "stage": "", "tags": "", "captured_at": "",
            "width": 0, "height": 0, "dhash": "0", "burst_group_id": 0,
            "is_burst_best": 1, "cull_score": 80, "aesthetic_score": 75,
            "publish_tier": "backup", "ai_comment": "", "vlm_analyzed": 0,
            "cull_flags_json": "[]", "ai_filtered": 0, "filter_categories_json": "[]",
            "facts_json": "{}", "light_json": "", "pick": "", "stars": 0,
            "reviewed": 0, "manual": 0, "scanned": 0, "use_raw": 0,
            "recipe_json": "{}", "auto_recipe_json": "{}",
        }
        vals = [record[c] if record.get(c) is not None else defaults.get(c) for c in cols]
        placeholders = ",".join("?" for _ in cols)
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != "id")
        sql = f"INSERT INTO photos ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT(id) DO UPDATE SET {updates}"
        with self._lock, self._conn as conn:
            conn.execute(sql, tuple(vals))

    def update_photo_fields(self, photo_id: str, fields: dict[str, Any]) -> None:
        if not fields:
            return
        sets = ",".join(f"{k}=?" for k in fields)
        vals = list(fields.values()) + [photo_id]
        with self._lock, self._conn as conn:
            conn.execute(f"UPDATE photos SET {sets} WHERE id=?", tuple(vals))

    def delete_photo(self, photo_id: str) -> None:
        self.execute("DELETE FROM photos WHERE id=?", (photo_id,))

    def insert_faces(self, photo_id: str, faces: list[dict[str, Any]], *, scanned: bool = False) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
            for f in faces:
                blob, dim = vec_to_blob(f.get("embedding"))
                self._conn.execute(
                    """
                    INSERT INTO faces (
                        id, photo_id, x, y, w, h, landmarks_json, landmarks_106_json,
                        embedding, embedding_dim,
                        det_score, sharpness, salience_score, ear, mar,
                        mouth_pucker, mouth_width_ratio, mouth_skew, yaw, pitch,
                        is_background, crop_rel_path, person_id, suggested_person_id,
                        cluster_id, assignment_source, confidence
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        f["id"], photo_id, f["x"], f["y"], f["w"], f["h"],
                        json.dumps(f.get("landmarks", [])),
                        json.dumps(f.get("landmarks_106", [])),
                        blob, dim,
                        f.get("det_score", 0.0), f.get("sharpness", 0.0),
                        f.get("salience_score", 0.0),
                        f.get("ear"), f.get("mar"),
                        f.get("mouth_pucker"), f.get("mouth_width_ratio"), f.get("mouth_skew"),
                        f.get("yaw"), f.get("pitch"),
                        1 if f.get("is_background") else 0,
                        f.get("crop_rel_path", ""),
                        f.get("person_id"), f.get("suggested_person_id"),
                        f.get("cluster_id"), f.get("assignment_source", "unassigned"),
                        f.get("confidence", 0.0),
                    ),
                )
            if scanned:
                self._conn.execute("UPDATE photos SET scanned=1 WHERE id=?", (photo_id,))

    def get_or_create_person(self, name: str, role_tag: str = "") -> dict[str, Any]:
        clean = name.strip()
        if not clean:
            raise ValueError("人物姓名不能为空")
        with self._lock:
            existing = self.fetchone("SELECT * FROM persons WHERE name=?", (clean,))
            if existing:
                if role_tag and not existing.get("role_tag"):
                    self.execute("UPDATE persons SET role_tag=? WHERE id=?", (role_tag, existing["id"]))
                    existing["role_tag"] = role_tag
                return existing
            pid = uuid.uuid4().hex[:16]
            self.execute(
                "INSERT INTO persons (id, name, role_tag, created_at) VALUES (?,?,?,?)",
                (pid, clean, role_tag.strip(), now_iso()),
            )
            return self.fetchone("SELECT * FROM persons WHERE id=?", (pid,))  # type: ignore

    def add_feedback(self, face_id: str, person_id: str, feedback_type: str) -> None:
        with self._lock:
            if feedback_type == "confirmed":
                self._conn.execute(
                    "DELETE FROM face_feedback WHERE face_id=? AND person_id=? AND feedback_type='rejected'",
                    (face_id, person_id),
                )
            else:
                self._conn.execute(
                    "DELETE FROM face_feedback WHERE face_id=? AND person_id=? AND feedback_type='confirmed'",
                    (face_id, person_id),
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO face_feedback (id, face_id, person_id, feedback_type, created_at)
                VALUES (?,?,?,?,?)
                """,
                (uuid.uuid4().hex[:16], face_id, person_id, feedback_type, now_iso()),
            )
            self._conn.commit()

    def list_batches(self) -> list[dict[str, Any]]:
        return self.fetchall(
            """
            SELECT batch_name, COUNT(*) as count,
                   SUM(CASE WHEN pick='P' THEN 1 ELSE 0 END) as picked_count,
                   MAX(captured_at) as latest_at
            FROM visible_photos
            GROUP BY batch_name
            ORDER BY latest_at DESC
            """
        )

    def get_face_counts(self, photo_ids: list[str]) -> dict[str, int]:
        """Count every detection via idx_faces_photo without fetching background vectors."""
        result = {}
        for start in range(0, len(photo_ids), 900):
            chunk = photo_ids[start:start + 900]
            marks = ",".join("?" for _ in chunk)
            rows = self.fetchall(
                f"SELECT photo_id, COUNT(*) AS n FROM faces WHERE photo_id IN ({marks}) GROUP BY photo_id",
                tuple(chunk),
            )
            result.update((r["photo_id"], r["n"]) for r in rows)
        return result

    def get_faces_for_photos(self, photo_ids: list[str], include_bg: bool = False, *, analysis: bool = False,
                             landmarks: bool = True) -> dict[str, list[dict[str, Any]]]:
        if not photo_ids:
            return {}
        if len(photo_ids) > 900:
            groups = {}
            for start in range(0, len(photo_ids), 900):
                groups.update(self.get_faces_for_photos(photo_ids[start:start + 900], include_bg, analysis=analysis, landmarks=landmarks))
            return groups
        placeholders = ",".join("?" for _ in photo_ids)
        bg_clause = "" if include_bg else "AND f.is_background=0"
        rows = self.fetchall(
            f"""
            SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h,
                   {"f.landmarks_106_json," if landmarks else ""}
                   {"f.embedding, f.embedding_dim," if analysis else ""}
                   {"f.landmarks_json," if analysis and landmarks else ""}
                   f.det_score, f.sharpness,
                   f.salience_score, f.ear, f.mar, f.mouth_pucker, f.mouth_width_ratio,
                   f.mouth_skew, f.yaw, f.pitch, f.is_background,
                   f.crop_rel_path, f.person_id, f.suggested_person_id, f.cluster_id,
                   f.assignment_source, f.confidence,
                   p1.name AS person_name, p2.name AS suggested_person_name
            FROM faces f
            LEFT JOIN persons p1 ON f.person_id = p1.id
            LEFT JOIN persons p2 ON f.suggested_person_id = p2.id
            WHERE f.photo_id IN ({placeholders}) {bg_clause}
            ORDER BY f.x ASC
            """,
            tuple(photo_ids),
        )
        out: dict[str, list[dict[str, Any]]] = {pid: [] for pid in photo_ids}
        for r in rows:
            out[r["photo_id"]].append(r)
        return out
