import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()
model = joblib.load("model.joblib")  # loaded once at startup, not per request


class Client(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "age": 30, "job": "blue-collar", "marital": "married",
                "education": "basic.9y", "default": "no", "housing": "yes",
                "loan": "no", "contact": "cellular", "month": "may",
                "day_of_week": "fri", "campaign": 2, "pdays": 999,
                "previous": 0, "poutcome": "nonexistent",
                "emp.var.rate": -1.8, "cons.price.idx": 92.893,
                "cons.conf.idx": -46.2, "euribor3m": 1.313,
                "nr.employed": 5099.1,
            }]
        }
    }


@app.post("/predict")
def predict(client: Client):
    row = pd.DataFrame([client.model_dump(by_alias=True)])
    prediction = model.predict(row)[0]
    prob_yes = model.predict_proba(row)[0][1]
    return {"prediction": prediction, "probability_yes": round(float(prob_yes), 3)}