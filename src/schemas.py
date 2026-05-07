from pydantic import BaseModel, Field


class PredictPayload(BaseModel):
    HighBP: float = Field(ge=0)
    HighChol: float = Field(ge=0)
    CholCheck: float = Field(ge=0)
    BMI: float = Field(ge=0)
    Smoker: float = Field(ge=0)
    Stroke: float = Field(ge=0)
    HeartDiseaseorAttack: float = Field(ge=0)
    PhysActivity: float = Field(ge=0)
    Fruits: float = Field(ge=0)
    Veggies: float = Field(ge=0)
    HvyAlcoholConsump: float = Field(ge=0)
    AnyHealthcare: float = Field(ge=0)
    NoDocbcCost: float = Field(ge=0)
    GenHlth: float = Field(ge=0)
    MentHlth: float = Field(ge=0)
    PhysHlth: float = Field(ge=0)
    DiffWalk: float = Field(ge=0)
    Sex: float = Field(ge=0)
    Age: float = Field(ge=0)
    Education: float = Field(ge=0)
    Income: float = Field(ge=0)


class FeedbackPayload(BaseModel):
    prediction_id: int
    actual_label: int = Field(ge=0, le=2)
