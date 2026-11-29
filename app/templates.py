"""Hypothetical templates v1.0. No claim of compatibility with any government form."""
from typing import Literal

from pydantic import Field, create_model

from app.models import Category, CommonFields, Draft, Evidence, Model, ShortText, Text


class Drainage(Model):
    issue_type: Literal["overflow", "blocked_drain", "open_manhole", "damaged_sewer"] | None = None
    sewage_entering_homes: bool | None = None
    recurrence: ShortText | None = None


class Water(Model):
    issue_type: Literal["no_supply", "low_pressure", "leak", "suspected_contamination"] | None = None
    supply_type: Literal["public_tap", "house_connection", "public_pipeline", "unknown"] | None = None
    visible_discoloration: bool | None = None
    consumer_reference: ShortText | None = None


class Waste(Model):
    issue_type: Literal["missed_collection", "dumping", "overflowing_bin", "burning"] | None = None
    waste_type: Literal["household", "construction", "mixed", "unknown"] | None = None
    last_collection: ShortText | None = None


class Roads(Model):
    issue_type: Literal["pothole", "damaged_surface", "subsidence", "damaged_footpath"] | None = None
    road_name: ShortText | None = None
    traffic_obstruction: bool | None = None
    approximate_size: ShortText | None = None


class Streetlight(Model):
    issue_type: Literal["not_working", "flickering", "damaged_pole", "exposed_wiring"] | None = None
    lights_affected: int | None = Field(default=None, ge=1, le=10000)
    pole_reference: ShortText | None = None


class Other(Model):
    issue_type: ShortText | None = None
    requested_help: Text | None = None


DETAILS = {
    Category.drainage: Drainage, Category.water: Water, Category.waste: Waste,
    Category.roads: Roads, Category.streetlight: Streetlight, Category.other: Other,
}
DEPARTMENTS = {
    Category.drainage: "Demo Sewerage and Drainage Cell",
    Category.water: "Demo Water Supply Cell",
    Category.waste: "Demo Solid Waste Management Cell",
    Category.roads: "Demo Roads and Public Works Cell",
    Category.streetlight: "Demo Street Lighting Cell",
    Category.other: "Demo Civic Triage Desk",
}
REQUIRED_COMMON = ["description", "state", "district", "local_body", "locality",
                   "street_or_landmark", "duration", "immediate_danger"]
REQUIRED_DETAILS = {
    Category.drainage: ["issue_type", "sewage_entering_homes"],
    Category.water: ["issue_type", "supply_type"],
    Category.waste: ["issue_type", "waste_type"],
    Category.roads: ["issue_type", "road_name", "traffic_obstruction"],
    Category.streetlight: ["issue_type", "lights_affected"],
    Category.other: ["issue_type", "requested_help"],
}
VERSION = "1.0"


def extraction_model(category: Category):
    """Selected template is the actual model response contract, not just prompt text."""
    return create_model(
        f"{category.value.title()}Extraction", __base__=Model,
        common=(CommonFields, ...), details=(DETAILS[category], ...),
        evidence=(list[Evidence], ...),
    )


def normalize(draft: Draft) -> Draft:
    if draft.category is None:
        if draft.details:
            raise ValueError("Select a category before providing category details")
        return draft
    # Reject foreign fields and validate all enums and bounds.
    details = DETAILS[draft.category].model_validate(draft.details)
    return Draft(category=draft.category, common=draft.common, details=details.model_dump())


def missing_fields(draft: Draft) -> list[str]:
    missing = [] if draft.category is not None else ["category"]
    missing.extend(f"common.{key}" for key in REQUIRED_COMMON if getattr(draft.common, key) is None)
    if draft.category is not None:
        missing.extend(f"details.{key}" for key in REQUIRED_DETAILS[draft.category]
                       if draft.details.get(key) is None)
    return missing


def catalog() -> list[dict]:
    return [dict(category=category, version=VERSION, department=DEPARTMENTS[category],
                 simulated=True, common_schema=CommonFields.model_json_schema(),
                 details_schema=model.model_json_schema(),
                 required_fields=[f"common.{k}" for k in REQUIRED_COMMON]
                                 + [f"details.{k}" for k in REQUIRED_DETAILS[category]])
            for category, model in DETAILS.items()]
