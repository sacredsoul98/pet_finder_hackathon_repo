"""Request/response models. Codes follow the Adoption Prediction data dictionary."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


PHOTO_FILENAME_PATTERN = r"^[0-9a-f]{9}-[0-9]{1,2}\.jpg$"  # e.g. 0008c5398-1.jpg


class PetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field("", max_length=200)
    type: Literal[1, 2] = Field(..., description="1 = dog, 2 = cat")
    age: int = Field(..., ge=0, le=300, description="Age in months")
    breed1: int = Field(..., ge=0, le=400, description="Breed id; 307 = mixed breed")
    breed2: int = Field(0, ge=0, le=400)
    gender: Literal[1, 2, 3] = Field(..., description="1 male, 2 female, 3 mixed group")
    color1: int = Field(..., ge=1, le=7)
    color2: int = Field(0, ge=0, le=7)
    color3: int = Field(0, ge=0, le=7)
    maturity_size: Literal[0, 1, 2, 3, 4] = 0
    fur_length: Literal[0, 1, 2, 3] = 0
    vaccinated: Literal[1, 2, 3] = 3
    dewormed: Literal[1, 2, 3] = 3
    sterilized: Literal[1, 2, 3] = 3
    health: Literal[0, 1, 2, 3] = 1
    quantity: int = Field(1, ge=1, le=20)
    fee: int = Field(0, ge=0, le=5000, description="Adoption fee in MYR")
    state: int = Field(0, ge=0, le=99999)
    video_amt: int = Field(0, ge=0, le=20)
    photo_amt: int = Field(0, ge=0, le=30)
    description: str = Field("", max_length=6000)
    photos: list[Annotated[str, Field(pattern=PHOTO_FILENAME_PATTERN)]] = Field(
        default_factory=list, max_length=30,
        description="Image file names in the local images folder, first one is the cover. "
                    "Their Vision results become photo features.")

    def to_raw(self, rescuer_listing_count: int = 1) -> dict:
        """Map to the column names the model was trained on."""
        return {
            "Name": self.name, "Type": self.type, "Age": self.age,
            "Breed1": self.breed1, "Breed2": self.breed2, "Gender": self.gender,
            "Color1": self.color1, "Color2": self.color2, "Color3": self.color3,
            "MaturitySize": self.maturity_size, "FurLength": self.fur_length,
            "Vaccinated": self.vaccinated, "Dewormed": self.dewormed,
            "Sterilized": self.sterilized, "Health": self.health,
            "Quantity": self.quantity, "Fee": self.fee, "State": self.state,
            "VideoAmt": self.video_amt, "PhotoAmt": self.photo_amt,
            "Description": self.description,
            "rescuer_listing_count": rescuer_listing_count,
        }


class Driver(BaseModel):
    factor: str
    effect: Literal["longer stay", "shorter stay"]
    weight: float


class LOSScore(BaseModel):
    model_version: str
    probabilities: list[float]
    speed_class: int
    speed_label: str
    expected_days: float
    expected_days_text: str = Field(..., description='e.g. "about 55 days in care"')
    daily_cost: float
    funding_gap: float
    currency: str
    drivers: list[Driver]


class ShelterIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=200)
    state: int = Field(0, ge=0, le=99999)


class ShelterOut(BaseModel):
    id: int
    name: str
    state: int
    pet_count: int = Field(0, description="Pets this shelter has added, any status")


class PetCreate(PetIn):
    shelter_id: int


class PetOut(BaseModel):
    id: int
    shelter_id: int
    name: str
    type: int
    age: int
    description: str
    status: str
    created_at: datetime
    quantity: int
    shelter: str
    photo_urls: list[str]
    score: LOSScore | None


class FeedItem(BaseModel):
    pet_id: int
    name: str
    species: Literal["dog", "cat"]
    age_months: int
    quantity: int
    shelter: str
    photo_url: str | None
    # Headline figure for the card: expected days in care, as a number and as text.
    expected_days: float
    expected_days_text: str = Field(..., description='e.g. "about 55 days in care"')
    # Secondary detail: the AdoptionSpeed bucket those days fall in.
    speed_label: str
    funding_gap: float
    currency: str
