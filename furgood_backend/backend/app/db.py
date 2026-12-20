from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (JSON, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Shelter(Base):
    __tablename__ = "shelters"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    state: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    pets: Mapped[list["Pet"]] = relationship(back_populates="shelter")


class Pet(Base):
    __tablename__ = "pets"
    id: Mapped[int] = mapped_column(primary_key=True)
    shelter_id: Mapped[int] = mapped_column(ForeignKey("shelters.id"), index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    type: Mapped[int] = mapped_column(Integer)
    age: Mapped[int] = mapped_column(Integer)
    breed1: Mapped[int] = mapped_column(Integer)
    breed2: Mapped[int] = mapped_column(Integer, default=0)
    gender: Mapped[int] = mapped_column(Integer)
    color1: Mapped[int] = mapped_column(Integer)
    color2: Mapped[int] = mapped_column(Integer, default=0)
    color3: Mapped[int] = mapped_column(Integer, default=0)
    maturity_size: Mapped[int] = mapped_column(Integer, default=0)
    fur_length: Mapped[int] = mapped_column(Integer, default=0)
    vaccinated: Mapped[int] = mapped_column(Integer, default=3)
    dewormed: Mapped[int] = mapped_column(Integer, default=3)
    sterilized: Mapped[int] = mapped_column(Integer, default=3)
    health: Mapped[int] = mapped_column(Integer, default=1)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    fee: Mapped[int] = mapped_column(Integer, default=0)
    state: Mapped[int] = mapped_column(Integer, default=0)
    video_amt: Mapped[int] = mapped_column(Integer, default=0)
    photo_amt: Mapped[int] = mapped_column(Integer, default=0)
    description: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="listed", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    shelter: Mapped[Shelter] = relationship(back_populates="pets")
    scores: Mapped[list["PetScore"]] = relationship(back_populates="pet",
                                                    order_by="PetScore.id.desc()")
    photos: Mapped[list["PetPhoto"]] = relationship(back_populates="pet",
                                                    order_by="PetPhoto.position")


class PetPhoto(Base):
    """A photo file for a pet, served from the local images folder by /media/pets/."""
    __tablename__ = "pet_photos"
    id: Mapped[int] = mapped_column(primary_key=True)
    pet_id: Mapped[int] = mapped_column(ForeignKey("pets.id"), index=True)
    filename: Mapped[str] = mapped_column(String(64))
    position: Mapped[int] = mapped_column(Integer, default=0)
    pet: Mapped[Pet] = relationship(back_populates="photos")


class PetScore(Base):
    """One row per scoring run, so scores stay traceable to a model version."""
    __tablename__ = "pet_scores"
    id: Mapped[int] = mapped_column(primary_key=True)
    pet_id: Mapped[int] = mapped_column(ForeignKey("pets.id"), index=True)
    model_version: Mapped[str] = mapped_column(String(80))
    probabilities: Mapped[list] = mapped_column(JSON)
    speed_class: Mapped[int] = mapped_column(Integer)
    expected_days: Mapped[float] = mapped_column(Float)
    daily_cost: Mapped[float] = mapped_column(Float)
    funding_gap: Mapped[float] = mapped_column(Float, index=True)
    currency: Mapped[str] = mapped_column(String(8))
    drivers: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    pet: Mapped[Pet] = relationship(back_populates="scores")


def make_session_factory(database_url: str):
    kwargs = {"pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(database_url, **kwargs)
    create_tables(engine)
    return engine, sessionmaker(engine, expire_on_commit=False)


# Arbitrary fixed key for the Postgres advisory lock that guards table creation.
SCHEMA_LOCK_KEY = 7_245_910


def create_tables(engine) -> None:
    """Create missing tables. Several API workers start at once against a new database,
    so on Postgres they take a lock first: one creates the tables, the others wait and
    then find them already there (otherwise they race and one crashes on startup)."""
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": SCHEMA_LOCK_KEY})
            Base.metadata.create_all(conn)
    else:
        Base.metadata.create_all(engine)
