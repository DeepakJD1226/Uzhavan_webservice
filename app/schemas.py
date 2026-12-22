from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Pair(BaseModel):
    en: str = Field(min_length=1)
    ta: str = Field(min_length=1)


class AnalyzeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(default="", max_length=2500)
    crop: str = Field(default="auto", max_length=40)
    district: str = Field(default="", max_length=80)
    growth_stage: str = Field(default="unknown", max_length=40)
    days_affected: int | None = Field(default=None, ge=0, le=365)
    rapid_spread: bool = False
    language: Literal["auto", "ta", "en"] = "auto"


class Candidate(BaseModel):
    condition_id: str
    score: float
    symptom_hits: list[str] = []
    image_score: float | None = None


class Selection(BaseModel):
    """The LLM can select supported records; it cannot invent treatment prose."""
    model_config = ConfigDict(extra="forbid")
    condition_id: str
    evidence_ids: list[str] = Field(min_length=1, max_length=5)
    day2_action_id: str
    day5_action_id: str


class PlanDay(BaseModel):
    day: int = Field(ge=1, le=7)
    title: Pair
    action: Pair
    source_ids: list[str]
    basis: Literal["source_adapted", "monitoring_protocol"]


class Advice(BaseModel):
    status: Literal["possible_match", "differential", "no_visible_disease", "needs_more_information", "out_of_scope"]
    title: Pair
    summary: Pair
    check: Pair
    caution: Pair
    urgency: Pair
    questions: list[Pair]
    plan: list[PlanDay]

    @model_validator(mode="after")
    def seven_unique_days(self):
        if [d.day for d in self.plan] != list(range(1, 8)):
            raise ValueError("Plan must contain ordered days 1 through 7")
        return self
