from pydantic import BaseModel, ConfigDict, Field


class TelcoCustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    SeniorCitizen: int = Field(..., ge=0, le=1)
    tenure: float = Field(..., ge=0)
    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    Churn: str


class PredictionResponse(BaseModel):
    predicted_monthly_charges: list[float]
    count: int
