from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.models.collision import ScreeningCompleteness
from app.models.satellite import DataFreshness, SatelliteCategory


class RiskLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DataConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INSUFFICIENT = "INSUFFICIENT"


class RiskComponentContributions(BaseModel):
    separation_score: float = Field(..., ge=0.0, le=100.0)
    urgency_score: float = Field(..., ge=0.0, le=100.0)
    relative_velocity_score: float = Field(..., ge=0.0, le=100.0)
    total_score: float = Field(..., ge=0.0, le=100.0)
    separation_weight: float
    urgency_weight: float
    relative_velocity_weight: float


class DataConfidenceAssessment(BaseModel):
    confidence_level: DataConfidenceLevel
    max_orbital_element_age_seconds: Optional[float] = None
    worst_freshness: DataFreshness
    screening_completeness: Optional[ScreeningCompleteness] = None
    refinement_status: str
    achieved_tolerance_seconds: Optional[float] = None
    is_boundary_constrained: bool
    missing_fields: List[str] = Field(default_factory=list)
    uncertainty_factors: List[str] = Field(default_factory=list)
    confidence_note: str


class RecommendedAction(BaseModel):
    action_code: str
    urgency_tier: str
    requires_data_verification: bool
    requires_additional_validation: bool
    summary: str


class ConjunctionRiskAssessment(BaseModel):
    event_id: str
    dataset_id: str
    object_a_norad_id: int
    object_a_name: str
    object_a_category: SatelliteCategory
    object_b_norad_id: int
    object_b_name: str
    object_b_category: SatelliteCategory
    tca_utc: datetime
    assessment_reference_time_utc: datetime
    time_until_tca_seconds: float
    is_past_conjunction: bool
    minimum_separation_km: float = Field(..., ge=0.0)
    relative_speed_km_s: float = Field(..., ge=0.0)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_classification: RiskLevel
    score_contributions: RiskComponentContributions
    data_confidence: DataConfidenceAssessment
    primary_factors: List[str] = Field(default_factory=list)
    recommended_priority: str
    recommended_action: RecommendedAction
    warnings: List[str] = Field(default_factory=list)
    scientific_limitations: List[str] = Field(default_factory=list)
    algorithm_version: str


class BatchRiskAssessmentSummary(BaseModel):
    total_assessed: int = Field(..., ge=0)
    counts_by_risk_level: Dict[str, int]
    counts_by_confidence_level: Dict[str, int]
    upcoming_conjunctions_count: int = Field(..., ge=0)
    past_conjunctions_count: int = Field(..., ge=0)
    highest_upcoming_risk_event_id: Optional[str] = None
    highest_upcoming_risk_score: Optional[float] = None
    highest_risk_event_id: Optional[str] = None
    highest_risk_score: Optional[float] = None
    screening_completeness: Optional[ScreeningCompleteness] = None
    computation_time_ms: float = Field(..., ge=0.0)
    algorithm_version: str


class BatchRiskAssessmentResponse(BaseModel):
    summary: BatchRiskAssessmentSummary
    assessments: List[ConjunctionRiskAssessment]
