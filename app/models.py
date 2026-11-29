"""API and persisted state. Null means unknown; missing information is never fabricated."""
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Language = Literal["en", "ta", "ml", "hi"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Category(StrEnum):
    drainage = "drainage"
    water = "water"
    waste = "waste"
    roads = "roads"
    streetlight = "streetlight"
    other = "other"


class Route(Model):
    category: Category
    confidence: float = Field(ge=0, le=1, description="Uncalibrated model estimate, not ASR confidence")
    reason: ShortText
    needs_clarification: bool


class CommonFields(Model):
    description: Text | None = Field(default=None, description="Citizen's factual account; no invented details")
    state: ShortText | None = None
    district: ShortText | None = None
    local_body: ShortText | None = Field(default=None, description="Municipality, corporation or gram panchayat name")
    locality: ShortText | None = None
    street_or_landmark: ShortText | None = None
    ward: ShortText | None = None
    pincode: Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]{5}$")] | None = None
    duration: ShortText | None = Field(default=None, description="As spoken, e.g. 'two days'; do not invent a date")
    immediate_danger: bool | None = Field(default=None, description="Ask whether anyone faces immediate danger")
    affected_people: int | None = Field(default=None, ge=1, le=1000000)


class Draft(Model):
    category: Category | None = None
    common: CommonFields = Field(default_factory=CommonFields)
    details: dict = Field(default_factory=dict)


class Evidence(Model):
    field: ShortText = Field(description="Dotted path such as common.locality or details.issue_type")
    quote: Text = Field(description="Exact supporting quote from the current citizen transcript")


class StartRequest(Model):
    language: Language = "en"


class TurnRequest(Model):
    expected_revision: int = Field(ge=0)
    text: Text


class RevisionRequest(Model):
    expected_revision: int = Field(ge=0)


class EditRequest(Model):
    expected_revision: int = Field(ge=0)
    # Full replacement is deliberate: prevents stale category-specific fields surviving a correction.
    draft: Draft


class SubmitRequest(Model):
    expected_revision: int = Field(ge=0)
    confirmed: Literal[True]
    consent_to_store: Literal[True]

    @field_validator("confirmed", "consent_to_store", mode="before")
    @classmethod
    def explicit_boolean(cls, value):
        if value is not True:
            raise ValueError("An explicit JSON true boolean is required")
        return value


class Status(StrEnum):
    registered = "registered"
    assigned = "assigned"
    in_progress = "in_progress"
    resolved = "resolved"
    closed = "closed"
    reopened = "reopened"


class StatusRequest(Model):
    expected_version: int = Field(ge=1)
    status: Status
    note: Text
    resolution_evidence: Text | None = None


class TurnRecord(Model):
    text: Text
    evidence: list[Evidence] = Field(default_factory=list)


class Session(Model):
    id: str
    token_hash: str
    language: Language
    revision: int = 0
    state: Literal["collecting", "ready", "submitted", "cancelled"] = "collecting"
    draft: Draft = Field(default_factory=Draft)
    route: Route | None = None
    turns: list[TurnRecord] = Field(default_factory=list)
    created_at: str
    expires_at: str
    tracking_id: str | None = None
