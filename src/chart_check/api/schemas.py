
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


class PredictionResponse(BaseModel):
    model_version: str
    is_mock: bool
    issue_scores: list[IssueScore] = Field(
        min_length=12,
        max_length=12,
    )
    warnings: list[Warning]
    disclaimer: str

    @model_validator(mode="after")
    def validate_categories(self):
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
