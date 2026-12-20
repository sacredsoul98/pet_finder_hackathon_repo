from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


@dataclass(frozen=True)
class Settings:
    database_url: str
    los_artifact_dir: Path
    care_costs_path: Path
    cors_origins: list[str]
    pet_images_dir: Path
    pet_metadata_dir: Path


def get_settings() -> Settings:
    return Settings(
        # Postgres in Docker Compose; SQLite fallback for quick local runs and tests.
        database_url=os.getenv("DATABASE_URL", f"sqlite:///{REPO_DIR / 'furgood_dev.db'}"),
        los_artifact_dir=Path(os.getenv("LOS_ARTIFACT_DIR", REPO_DIR / "artifacts" / "los")),
        care_costs_path=Path(os.getenv("CARE_COSTS_PATH",
                                       BACKEND_DIR / "ml" / "care_costs.json")),
        cors_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()],
        # Competition photos: served locally only, never copied into the repo or image.
        pet_images_dir=Path(os.getenv(
            "PET_IMAGES_DIR",
            REPO_DIR.parent / "petfinder_dataset" / "petfinder-adoption-prediction" / "train_images")),
        # Google Vision results per photo, same file names with .json (photo features).
        pet_metadata_dir=Path(os.getenv(
            "PET_METADATA_DIR",
            REPO_DIR.parent / "petfinder_dataset" / "petfinder-adoption-prediction" / "train_metadata")),
    )
