from fastapi import FastAPI
from pydantic import BaseModel,Field
import joblib
import pandas as pd
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH=BASE_DIR/"models"/"risk_model_v1.joblib"
FEATURES_PATH=BASE_DIR/"models"/"feature_columns.joblib"

app=FastAPI(title="Cancer risk level prediction API")

model=joblib.load(MODEL_PATH)
feature_columns=joblib.load(FEATURES_PATH)
print("model loaded successfully!")
print("features:",feature_columns)

class PredictionInput(BaseModel):
    Age:int=Field(ge=25,le=90)
    Smoking:int=Field(ge=0,le=10)
    Alcohol_Use:int=Field(ge=0,le=10)
    Obesity:int=Field(ge=0,le=10)
    Diet_Red_Meat:int=Field(ge=0,le=10)
    Diet_Salted_Processed:int=Field(ge=0,le=10)
    Fruit_Veg_Intake:int=Field(ge=0,le=10)
    Air_Pollution:int=Field(ge=0,le=10)

@app.post("/predict")
def predict_risk(data:PredictionInput):
    input_data=pd.DataFrame(             #convert incoming input into dataframe
        [data.model_dump()],
        columns=feature_columns
    )
    prediction=model.predict(input_data)[0]
    probabilities=model.predict_proba(input_data)[0]
    class_probabilities={
        str(class_name):round(float(probability),4)
        for class_name,probability in zip(
            model.classes_,probabilities
        )
    }
    return{
        "preducted_risk_leve":str(prediction),
        "class_probabilities":class_probabilities
    }

@app.get("/")
def home():
    return{"message":"cancer risk level  prediction API is runnig"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)