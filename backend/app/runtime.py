from __future__ import annotations

import threading
from pathlib import Path

from .config import config_manager
from .database import Database
from .services.face_engine import FaceEngine
from .services.library import preview_cache
from .services.portrait_studio import SubjectMatteEngine


class RuntimeContext:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._db: Database | None = None
        self._face_engine: FaceEngine | None = None
        self._matte_engine: SubjectMatteEngine | None = None

    @property
    def library_dir(self) -> Path:
        return config_manager.settings.active_dir

    @property
    def db(self) -> Database:
        with self._lock:
            target = self.library_dir
            if self._db is None or self._db.library_dir != target:
                if self._db is not None:
                    self._db.close()
                preview_cache.clear()
                if self._matte_engine is not None:
                    self._matte_engine.clear_cache()
                self._db = Database(target)
            return self._db

    @property
    def face_engine(self) -> FaceEngine:
        with self._lock:
            if self._face_engine is None:
                self._face_engine = FaceEngine(Path(config_manager.settings.models_dir))
            return self._face_engine

    @property
    def matte_engine(self) -> SubjectMatteEngine:
        with self._lock:
            if self._matte_engine is None:
                self._matte_engine = SubjectMatteEngine(Path(config_manager.settings.models_dir))
            return self._matte_engine

    def reload_library(self, new_dir: str) -> None:
        with self._lock:
            config_manager.update({"library_dir": new_dir})
            if self._db is not None:
                self._db.close()
                self._db = None
            preview_cache.clear()
            if self._matte_engine is not None:
                self._matte_engine.clear_cache()
            _ = self.db


runtime = RuntimeContext()
