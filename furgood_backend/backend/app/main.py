"""FurGood API: length-of-stay scoring, shelters, pets and the donor feed."""
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.db import Pet, PetPhoto, PetScore, Shelter, make_session_factory
from app.schemas import (PHOTO_FILENAME_PATTERN, FeedItem, LOSScore, PetCreate, PetIn,
                         PetOut, ShelterIn, ShelterOut)
from ml.image_meta import load_metas, photo_features
from ml.los import SPEED_LABELS, LOSModel, format_expected_days


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.engine, app.state.Session = make_session_factory(s.database_url)
    if not (s.los_artifact_dir / "model.txt").exists():
        raise RuntimeError(f"No length-of-stay model in {s.los_artifact_dir}. "
                           "Train it first: python -m ml.train_los (see README).")
    app.state.los = LOSModel(s.los_artifact_dir, s.care_costs_path)
    yield
    app.state.engine.dispose()


settings = get_settings()
app = FastAPI(title="FurGood API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def get_db(request: Request):
    with request.app.state.Session() as session:
        yield session


def get_los(request: Request) -> LOSModel:
    return request.app.state.los


def _photo_inputs(photos: list[str]) -> dict:
    """Photo features from the Vision results of a pet's photos (all NaN if none)."""
    stems = [fn.rsplit(".", 1)[0] for fn in photos]
    feats, labels = photo_features(load_metas(settings.pet_metadata_dir, stems))
    return {**feats, "ImageLabels": labels}


def _score(los: LOSModel, pet: PetIn, rescuer_count: int) -> LOSScore:
    raw = {**pet.to_raw(rescuer_count), **_photo_inputs(pet.photos)}
    r = los.score(pd.DataFrame([raw]))[0]
    return LOSScore(model_version=los.version,
                    expected_days_text=format_expected_days(r.expected_days),
                    **{k: v for k, v in r.__dict__.items() if k != "expected_class_index"})


WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PHOTO_RE = re.compile(PHOTO_FILENAME_PATTERN)


def _photo_url(filename: str) -> str:
    return f"/media/pets/{filename}"


def _to_out(p: Pet) -> PetOut:
    s = p.scores[0] if p.scores else None
    score = None
    if s is not None:
        score = LOSScore(model_version=s.model_version, probabilities=s.probabilities,
                         speed_class=s.speed_class, speed_label=SPEED_LABELS[s.speed_class],
                         expected_days=s.expected_days,
                         expected_days_text=format_expected_days(s.expected_days),
                         daily_cost=s.daily_cost,
                         funding_gap=s.funding_gap, currency=s.currency, drivers=s.drivers)
    return PetOut(id=p.id, shelter_id=p.shelter_id, name=p.name, type=p.type, age=p.age,
                  description=p.description, status=p.status, created_at=p.created_at,
                  quantity=p.quantity, shelter=p.shelter.name,
                  photo_urls=[_photo_url(ph.filename) for ph in p.photos],
                  score=score)


@app.get("/", include_in_schema=False)
def donor_page():
    """The donor feed web page (static HTML that calls this API)."""
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/media/pets/{filename}", include_in_schema=False)
def pet_photo(filename: str):
    """Serve a pet photo from the local images folder. Only plain image file names
    are accepted, so no other file on disk can be reached."""
    if not PHOTO_RE.fullmatch(filename):
        raise HTTPException(404, "Photo not found")
    path = settings.pet_images_dir / filename
    if not path.is_file():
        raise HTTPException(404, "Photo not found")
    return FileResponse(path, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/health")
def health(los: LOSModel = Depends(get_los)):
    return {"status": "ok", "los_model": los.version}


@app.get("/api/v1/los/model")
def los_model_card(los: LOSModel = Depends(get_los)):
    """Validation results shown to judges and shelters (no training data exposed)."""
    m = los.meta
    return {"model_version": m["model_version"], "n_rows": m["n_rows"],
            "cv": {k: v for k, v in m["cv"].items() if k != "confusion_matrix_lightgbm"},
            "cost_assumptions_status": los.care.get("_status", "")}


@app.post("/api/v1/los/score", response_model=LOSScore)
def score_pet(pet: PetIn, rescuer_listing_count: int = Query(1, ge=1, le=10000),
              los: LOSModel = Depends(get_los)):
    """Stateless scoring: judges can test any new pet without creating records."""
    return _score(los, pet, rescuer_listing_count)


@app.post("/api/v1/shelters", response_model=ShelterOut, status_code=201)
def create_shelter(body: ShelterIn, db: Session = Depends(get_db)):
    sh = Shelter(name=body.name, state=body.state)
    db.add(sh)
    db.commit()
    return ShelterOut(id=sh.id, name=sh.name, state=sh.state)


@app.get("/api/v1/shelters", response_model=list[ShelterOut])
def list_shelters(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
                  db: Session = Depends(get_db)):
    """All shelters, oldest first, with how many pets each has added."""
    counts = (select(Pet.shelter_id, func.count().label("n"))
              .group_by(Pet.shelter_id).subquery())
    q = (select(Shelter, func.coalesce(counts.c.n, 0))
         .outerjoin(counts, counts.c.shelter_id == Shelter.id)
         .order_by(Shelter.id).limit(limit).offset(offset))
    return [ShelterOut(id=sh.id, name=sh.name, state=sh.state, pet_count=n)
            for sh, n in db.execute(q).all()]


@app.post("/api/v1/pets", response_model=PetOut, status_code=201)
def create_pet(body: PetCreate, db: Session = Depends(get_db),
               los: LOSModel = Depends(get_los)):
    shelter = db.get(Shelter, body.shelter_id)
    if shelter is None:
        raise HTTPException(404, "Shelter not found")
    pet = Pet(shelter_id=shelter.id, **body.model_dump(exclude={"shelter_id", "photos"}))
    db.add(pet)
    db.flush()
    for i, fn in enumerate(body.photos):
        db.add(PetPhoto(pet_id=pet.id, filename=fn, position=i))
    listings = db.scalar(select(func.count()).select_from(Pet)
                         .where(Pet.shelter_id == shelter.id))
    sc = _score(los, PetIn(**body.model_dump(exclude={"shelter_id"})), int(listings))
    db.add(PetScore(pet_id=pet.id, **sc.model_dump(exclude={"speed_label",
                                                                  "expected_days_text"})))
    db.commit()
    db.refresh(pet)
    return _to_out(pet)


@app.get("/api/v1/pets", response_model=list[PetOut])
def list_pets(shelter_id: int | None = None, species: Literal["dog", "cat"] | None = None,
              status: str | None = Query(None, max_length=20),
              limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0),
              db: Session = Depends(get_db)):
    """Pets with their latest score, newest first. Filter by shelter, species or status.
    (The donor feed is the ranked view; this is the plain list for shelters and admins.)"""
    if shelter_id is not None and db.get(Shelter, shelter_id) is None:
        raise HTTPException(404, "Shelter not found")
    q = select(Pet).options(selectinload(Pet.scores), selectinload(Pet.photos),
                            selectinload(Pet.shelter))
    if shelter_id is not None:
        q = q.where(Pet.shelter_id == shelter_id)
    if species:
        q = q.where(Pet.type == (1 if species == "dog" else 2))
    if status:
        q = q.where(Pet.status == status)
    q = q.order_by(Pet.id.desc()).limit(limit).offset(offset)
    return [_to_out(p) for p in db.scalars(q).all()]


@app.get("/api/v1/pets/{pet_id}", response_model=PetOut)
def get_pet(pet_id: int, db: Session = Depends(get_db)):
    pet = db.get(Pet, pet_id)
    if pet is None:
        raise HTTPException(404, "Pet not found")
    return _to_out(pet)


@app.get("/api/v1/feed", response_model=list[FeedItem])
def donor_feed(species: Literal["dog", "cat"] | None = None,
               limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
               db: Session = Depends(get_db)):
    """Listed pets ranked by funding gap: the long-stayers who need help most."""
    latest = (select(PetScore.pet_id, func.max(PetScore.id).label("sid"))
              .group_by(PetScore.pet_id).subquery())
    q = (select(Pet, PetScore, Shelter)
         .join(latest, latest.c.pet_id == Pet.id)
         .join(PetScore, PetScore.id == latest.c.sid)
         .join(Shelter, Shelter.id == Pet.shelter_id)
         .where(Pet.status == "listed"))
    if species:
        q = q.where(Pet.type == (1 if species == "dog" else 2))
    q = q.order_by(PetScore.funding_gap.desc(), Pet.id).limit(limit).offset(offset)
    return [FeedItem(pet_id=p.id, name=p.name or "Unnamed", species="dog" if p.type == 1
                     else "cat", age_months=p.age, quantity=p.quantity, shelter=sh.name,
                     photo_url=_photo_url(p.photos[0].filename) if p.photos else None,
                     expected_days=s.expected_days,
                     expected_days_text=format_expected_days(s.expected_days),
                     speed_label=SPEED_LABELS[s.speed_class],
                     funding_gap=s.funding_gap, currency=s.currency)
            for p, s, sh in db.execute(q).all()]
