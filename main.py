from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings

warnings.filterwarnings('ignore')

app = FastAPI()

class InputData(BaseModel):
    values: list[float]

@app.post("/optimasi")
def optimasi(data: InputData):
    series = pd.Series(data.values, dtype=float)

    model = ExponentialSmoothing(
        series,
        trend='add',
        seasonal='add',
        seasonal_periods=12
    )

    fit = model.fit(optimized=True)

    alpha = round(max(0.01, min(0.99, float(fit.params['smoothing_level']))),    4)
    beta  = round(max(0.01, min(0.99, float(fit.params['smoothing_trend']))),    4)
    gamma = round(max(0.01, min(0.99, float(fit.params['smoothing_seasonal']))), 4)

    return {
        'alpha': alpha,
        'beta':  beta,
        'gamma': gamma,
    }

