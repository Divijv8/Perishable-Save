"""Typed, validated access to ``configs/sim.yaml``."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

CATEGORIES = ("dairy", "bakery", "eggs_protein", "fruits", "vegetables")
PROFILES = ("residential", "tech_park", "student", "premium")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sim.yaml"


class Store(BaseModel):
    id: str
    name: str
    profile: str
    area_sqft: int
    scale: float = Field(gt=0)
    fefo_compliance: float = Field(ge=0, le=1)
    category_mult: dict[str, float]
    sku_mult: dict[str, float] = {}

    @field_validator("profile")
    @classmethod
    def _profile_known(cls, v: str) -> str:
        if v not in PROFILES:
            raise ValueError(f"unknown profile {v!r}; expected one of {PROFILES}")
        return v


class Profile(BaseModel):
    dow_mult: list[float] = Field(min_length=7, max_length=7)
    hour_peaks: list[tuple[float, float, float]]
    hour_floor: float = Field(ge=0)
    month_mult: list[float] = Field(min_length=12, max_length=12)


class HourTilt(BaseModel):
    morning: float = 1.0
    evening: float = 1.0


class Category(BaseModel):
    freshness_at_receipt: tuple[float, float]
    damage_rate: float = Field(ge=0, lt=1)
    dispersion: float = Field(gt=0)
    elasticity: float = Field(ge=0)


class Sku(BaseModel):
    id: str
    name: str
    category: str
    shelf_life_days: int = Field(ge=1)
    unit_cost: float = Field(gt=0)
    mrp: float = Field(gt=0)
    case_pack: int = Field(ge=1)
    moq: int = Field(ge=0)
    lead_time_days: int = Field(ge=1)
    base_daily: float = Field(gt=0)
    rain_sens: float = 0.0
    season: list[float] = Field(default_factory=lambda: [1.0] * 12, min_length=12, max_length=12)

    @field_validator("category")
    @classmethod
    def _category_known(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"unknown category {v!r}")
        return v

    @model_validator(mode="after")
    def _margin_positive(self) -> Sku:
        if self.mrp <= self.unit_cost:
            raise ValueError(f"{self.id}: mrp must exceed unit_cost")
        return self


class Festival(BaseModel):
    name: str
    date: date
    days_before: int = 0
    duration: int = 1
    effects: dict[str, float]


class Weather(BaseModel):
    rain_prob_by_month: list[float] = Field(min_length=12, max_length=12)
    persistence: float
    overall_rain_lift: float
    heavy_rain_share: float
    heavy_rain_extra_lift: float
    delivery_delay_prob_heavy: float


class SalaryWeek(BaseModel):
    days: int
    lift: float


class Cricket(BaseModel):
    season_start: date
    season_end: date
    match_prob: float
    final_date: date
    final_lift_mult: float
    evening_hours: list[int]
    category_lift: dict[str, float]
    store_mult: dict[str, float]


class Promos(BaseModel):
    per_sku_store_per_year: float
    length_days: tuple[int, int]
    discount: tuple[float, float]


class Trend(BaseModel):
    annual_growth: float


class Noise(BaseModel):
    day_sigma: float
    store_day_sigma: float


class SimParams(BaseModel):
    receipt_hour: int = Field(ge=0, le=23)
    order_cutoff_hour: int = Field(ge=0, le=23)
    cold_storage_days_of_cover: float
    initial_days_of_cover: float


class P0Params(BaseModel):
    buffer: float = 0.6
    panic_bump: float = 0.5


class P1Params(BaseModel):
    window_days: int = Field(default=7, ge=2)
    service_level: float = Field(default=0.95, gt=0, lt=1)


class NewsvendorParams(BaseModel):
    service_level: float = Field(default=0.95, gt=0, lt=1)


class SmartParams(BaseModel):
    """P3cr / P4 / P5: per-SKU critical ratio from unit economics."""
    service_level: float = Field(default=0.95, gt=0, lt=1)   # used only if the CR is off
    stockout_penalty: float = Field(default=1.0, ge=0)       # goodwill, x MRP per lost unit
    salvage_frac: float = Field(default=0.0, ge=0, lt=1)     # share of would-be waste recovered


class Markdown(BaseModel):
    schedule: dict[int, float] = {1: 0.40, 2: 0.20}   # days left -> discount
    visibility: float = Field(default=0.5, ge=0, le=1)  # share of shoppers who see the badge
    demand_haircut: float = Field(default=0.8, gt=0)    # flag if it dies even at -20% demand

    @field_validator("schedule")
    @classmethod
    def _discounts_valid(cls, v: dict[int, float]) -> dict[int, float]:
        if any(k < 1 or not 0 <= d < 1 for k, d in v.items()):
            raise ValueError("markdown schedule: days left >= 1, discount in [0, 1)")
        return v


class Policies(BaseModel):
    p0: P0Params = P0Params()
    p1: P1Params = P1Params()
    p2: NewsvendorParams = NewsvendorParams()
    p3: NewsvendorParams = NewsvendorParams()
    p3cr: SmartParams = SmartParams()
    p4: SmartParams = SmartParams()
    p5: SmartParams = SmartParams(salvage_frac=0.3)


class Sweep(BaseModel):
    param: str
    values: list[float] = Field(min_length=2)


class EvalParams(BaseModel):
    val_start: date = date(2025, 10, 1)
    test_start: date
    sweeps: dict[str, Sweep] = {}


class Config(BaseModel):
    seed: int
    start_date: date
    n_days: int = Field(ge=14)
    output_dir: str
    stores: list[Store]
    profiles: dict[str, Profile]
    category_hour_tilt: dict[str, HourTilt]
    categories: dict[str, Category]
    skus: list[Sku]
    festivals: list[Festival]
    weather: Weather
    salary_week: SalaryWeek
    cricket: Cricket
    promos: Promos
    trend: Trend
    noise: Noise
    sim: SimParams
    policies: Policies = Policies()
    markdown: Markdown | None = Markdown()
    eval: EvalParams | None = None

    @model_validator(mode="after")
    def _cross_checks(self) -> Config:
        ids = [s.id for s in self.skus]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate SKU ids")
        sku_ids = set(ids)
        for st in self.stores:
            missing = set(CATEGORIES) - set(st.category_mult)
            if missing:
                raise ValueError(f"{st.id}: category_mult missing {missing}")
            unknown = set(st.sku_mult) - sku_ids
            if unknown:
                raise ValueError(f"{st.id}: sku_mult has unknown SKUs {unknown}")
        valid_keys = {"all", *CATEGORIES, *sku_ids}
        for f in self.festivals:
            bad = set(f.effects) - valid_keys
            if bad:
                raise ValueError(f"festival {f.name}: unknown effect keys {bad}")
        for p in PROFILES:
            if p not in self.profiles:
                raise ValueError(f"profile {p!r} not configured")
        return self

    @property
    def max_shelf_life(self) -> int:
        return max(s.shelf_life_days for s in self.skus)

    @property
    def max_lead_time(self) -> int:
        return max(s.lead_time_days for s in self.skus)

    def output_path(self) -> Path:
        p = Path(self.output_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)
