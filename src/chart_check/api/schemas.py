
from typing import Literal

from pydantic import BaseModel, Field, model_validator


IssueCategory = Literal[
    "3d",
    "discretized continuous variable",
    "dual axis",
    "inappropriate axis range",
    "inappropriate item order",
    "inappropriate use of line chart",
    "inappropriate use of pie chart",
    "inconsistent binning size",
    "inconsistent tick intervals",
    "inverted axis",
    "misrepresentation",
    "truncated axis",
]

TARGET_LABELS = [
    "3d",
    "discretized continuous variable",
    "dual axis",
    "inappropriate axis range",
    "inappropriate item order",
    "inappropriate use of line chart",
    "inappropriate use of pie chart",
    "inconsistent binning size",
    "inconsistent tick intervals",
    "inverted axis",
    "misrepresentation",
    "truncated axis",
]


class IssueScore(BaseModel):
    category: IssueCategory
    score: float = Field(ge=0, le=1)


class Warning(IssueScore):
    explanation: str


class AxisCheck(BaseModel):
    """Rule-based check of the value axis of a bar chart (chart_check.axis_check).

    Separate from the model: it reads the axis numbers with OCR and does not
    change the model's scores or decision.
    """
    status: Literal["truncated", "from_zero", "unknown"]
    reason: str
    lowest_tick: float | None = None


class PredictionResponse(BaseModel):
    model_version: str
    is_mock: bool
    # 12 scores, or none at all when the chart gate rejected the upload
    # (checked in validate_categories).
    issue_scores: list[IssueScore] = Field(max_length=12)
    warnings: list[Warning]
    disclaimer: str
    category_score_type: Literal["conditional_on_misleading"] | None = None
    binary_score: float | None = Field(default=None, ge=0, le=1)
    # With score_calibration, binary_score and issue_scores are temperature
    # scaled; raw_binary_score is the model's own output.
    raw_binary_score: float | None = Field(default=None, ge=0, le=1)
    score_calibration: Literal["temperature_scaled_on_validation"] | None = None
    is_misleading: bool | None = None
    top_categories: list[IssueScore] | None = Field(default=None, max_length=2)
    # Chart gate (docs/gate.md). Absent when the gate is off.
    is_chart: bool | None = None
    chart_score: float | None = Field(default=None, ge=0, le=1)
    gate_version: str | None = None
    message: str | None = None
    # Rule-based axis check; absent when OCR is not installed or it failed.
    axis_check: AxisCheck | None = None

    @model_validator(mode="after")
    def validate_categories(self):
        if self.is_chart is False:
            # Not a chart: nothing was classified, so no score may be shown.
            if self.issue_scores or self.warnings or self.top_categories or self.is_misleading is not None:
                raise ValueError("A rejected upload has no issue scores.")
            return self

        categories = [
            issue.category for issue in self.issue_scores
        ]

        if categories != TARGET_LABELS:
            raise ValueError(
                "Issue categories must follow the agreed order."
            )

        return self


class ErrorResponse(BaseModel):
    detail: str


class ModelsResponse(BaseModel):
    # Names accepted by the "model" parameter of /predict.
    models: list[str]
    # The model used when a request names none; None means the mock.
    default: str | None


class ChartCheckResponse(BaseModel):
    # False when the image does not look like a chart.
    is_chart: bool
    # How strongly the detector sees a chart, from 0 to 1.
    score: float = Field(ge=0, le=1)
    # Below this score, the image is not considered a chart.
    threshold: float = Field(ge=0, le=1)
    model_version: str
    # What to tell the visitor when it is not a chart.
    message: str
    disclaimer: str
