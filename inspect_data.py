import pandas as pd
import json

df=pd.read_csv("cancer-risk-factors.csv")
features=[
    "Age",
    "Smoking",
    "Alcohol_Use",
    "Obesity",
    "Diet_Red_Meat",
    "Diet_Salted_Processed",
    "Fruit_Veg_Intake",
    "Air_Pollution"
]
print(df[features].describe().T)

print("\nFirst valid record:")
sample=df[features].iloc[0].to_dict()
print(json.dumps(sample,indent=4))
print("\nUnique values:")
for column in features:
    print(column, sorted(df[column].dropna().unique()))