from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(
    os.environ.get("RETOUCH_CONFIG") or os.environ.get("AUTOSELECTZP_CONFIG") or str(ROOT_DIR / "config.json")
)


class StyleProfile(BaseModel):
    name: str
    scene: str = "auto"
    paired: bool = False
    count: int = 1
    mid: float = 128.0
    tone_range: float = 160.0
    color75: float = 70.0
    offset: dict[str, float] = Field(default_factory=dict)
    improvement: float = 0.0


class AppSettings(BaseModel):
    library_dir: str = str(ROOT_DIR / "library_data")
    models_dir: str = str(ROOT_DIR / "models")
    import_mode: Literal["reference"] = "reference"

    @field_validator("import_mode", mode="before")
    @classmethod
    def reference_only(cls, value):
        return "reference"

    default_look: str = "natural"
    default_scene: str = "auto"
    default_strength: int = 1
    use_raw_when_available: bool = False
    auto_straighten: bool = True
    auto_smart_crop: bool = False
    auto_learn_develop: bool = True
    auto_learn_cull: bool = True
    auto_face_lift: bool = True
    auto_portrait_glow: float = 48.0
    auto_de_shine: float = 40.0
    auto_eye_bright: float = 35.0
    auto_subject_pop: bool = True
    passerby_min_rel_size: float = 0.022
    passerby_min_sharpness: float = 16.0
    passerby_max_yaw: float = 68.0
    cull_max_pitch_down: float = 21.0
    cull_mouth_pucker_threshold: float = 0.48
    face_auto_threshold: float = 0.60
    face_suggest_threshold: float = 0.42
    face_cluster_eps: float = 0.42
    # Optional Vision LLM (VLM) Aesthetic & Semantic Advisor (100% offline when disabled)
    vlm_enabled: bool = False
    vlm_preset: str = "gemini"
    vlm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    vlm_api_key: str = ""
    vlm_model: str = "gemini-2.5-flash"
    vlm_concurrency: int = 3
    custom_profiles: list[StyleProfile] = Field(default_factory=list)
    saved_preset: dict[str, Any] | None = None

    @field_validator("library_dir", "models_dir", mode="before")
    @classmethod
    def workstation_path(cls, value, info):
        default = ROOT_DIR / ("library_data" if info.field_name == "library_dir" else "models")
        if not isinstance(value, (str, Path)):
            raise ValueError("需要本机路径")
        path = Path(value or default)
        if not path.is_absolute() or path.drive.startswith("\\\\") or ".." in path.parts:
            raise ValueError("请填写本机绝对路径")
        if path.resolve().drive.startswith("\\\\"):
            raise ValueError("工作目录不能重定向到网络共享")
        return str(path)

    def client_settings(self) -> dict[str, Any]:
        data = self.model_dump()
        data["vlm_api_key"] = "••••••••" if self.vlm_api_key else ""
        return data

    @property
    def active_dir(self) -> Path:
        return Path(self.library_dir)


class ConfigManager:
    def __init__(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.path = path
        self._settings = self._load()

    def _load(self) -> AppSettings:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8-sig"))
                return AppSettings.model_validate(data)
            except (OSError, ValueError) as exc:
                raise ValueError(f"无法读取配置，已保留原文件。{self.path}") from exc
        s = AppSettings()
        self._write(s)
        return s

    def _write(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Unique sibling files avoid overwriting a pre-existing .tmp or following its links.
        with tempfile.TemporaryDirectory(dir=self.path.parent, prefix=".settings-") as temp:
            staged = Path(temp) / "settings.tmp"
            staged.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
            os.replace(staged, self.path)

    @property
    def settings(self) -> AppSettings:
        return self._settings

    def update(self, patch: dict[str, Any]) -> AppSettings:
        merged = self._settings.model_dump()
        merged.update(patch)
        updated = AppSettings.model_validate(merged)
        self._write(updated)
        self._settings = updated
        return self._settings

    def save(self) -> None:
        self._write(self._settings)


config_manager = ConfigManager()
