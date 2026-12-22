from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import sklearn

import pickle

with open("diabetes_pipeline.pkl", "rb") as f:
    model = pickle.load(f)
    
app = FastAPI(
    title="Diabetes Prediction API",
    description="Predict Diabetes using GaussianNB + StandardScaler",
    version="1.0"
)

class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

@app.post("/predict")
def predict(data: DiabetesInput):
    # Convert input to numpy array
    input_array = np.array([[
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]])

    # Make prediction
    prediction = model.predict(input_array)[0]

    return {
        "prediction": int(prediction),
        "result": "Diabetic" if prediction == 1 else "Not Diabetic"
    }
