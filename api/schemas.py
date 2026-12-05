"""Request and response models (Pydantic). Invalid input is rejected with a 422 error."""
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from api.service import build_feature_dict


class PredictRequest(BaseModel):
    limit_bal: int = Field(..., ge=0, le=10_000_000, description="Credit limit (NT dollars in the source data)")
    education: int = Field(..., ge=0, le=6, description="1 graduate school, 2 university, 3 high school, 4 others")
    pay_status: List[int] = Field(
        ..., min_length=6, max_length=6,
        description="Repayment status for the last 6 months, LATEST FIRST. -2 and -1 or 0: paid on time or revolving; "
                    "1 to 9: months of payment delay")
    bill_amounts: List[float] = Field(..., min_length=6, max_length=6,
                                      description="Bill statement amounts for the last 6 months, latest first")
    payment_amounts: List[float] = Field(..., min_length=6, max_length=6,
                                         description="Amounts paid in the last 6 months, latest first")
    explain: bool = Field(True, description="Include the main factors behind the estimate")

    @field_validator("pay_status")
    @classmethod
    def _pay_status_range(cls, v):
        if any(x < -2 or x > 9 for x in v):
            raise ValueError("each pay_status value must be between -2 and 9")
        return v

    @field_validator("bill_amounts")
    @classmethod
    def _bill_range(cls, v):
        if any(abs(x) > 100_000_000 for x in v):
            raise ValueError("bill amounts must be within +/- 100,000,000")
        return v

    @field_validator("payment_amounts")
    @classmethod
    def _payment_range(cls, v):
        if any(x < 0 or x > 100_000_000 for x in v):
            raise ValueError("payment amounts must be between 0 and 100,000,000")
        return v

    def to_features(self) -> dict:
        return build_feature_dict(self.limit_bal, self.education, self.pay_status,
                                  self.bill_amounts, self.payment_amounts)

    model_config = {"json_schema_extra": {"example": {
        "limit_bal": 50000, "education": 2,
        "pay_status": [0, 0, 1, 0, 0, 0],
        "bill_amounts": [12000, 11500, 11000, 10000, 9500, 9000],
        "payment_amounts": [1500, 1500, 1200, 1000, 1000, 900],
        "explain": True}}}


class Factor(BaseModel):
    feature: str
    label: str
    value: float
    reference: Optional[float] = None
    effect: float
    direction: str


class Thresholds(BaseModel):
    review_from: float
    decline_from: float


class PredictResponse(BaseModel):
    default_probability: float
    band: str
    thresholds: Thresholds
    top_factors: Optional[List[Factor]] = None
    explanation_method: Optional[str] = None
    effect_unit: Optional[str] = None
    warnings: List[str] = []
    model_version: str
    disclaimer: str
