from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load saved model
model = joblib.load("discount_classifier.pkl")

class ProductInput(BaseModel):
    Product_Name: str
    Current_Price: float
    Old_Price: float
    Category: str = None

@app.post("/predict")
def predict_discount(data: ProductInput):
    # Prepare DataFrame for model
    input_df = pd.DataFrame([{
        "Product Name": data.Product_Name,
        "Current Price": float(data.Current_Price),
        "Old Price": float(data.Old_Price),
        "Category": data.Category if data.Category else "Unknown"
    }])

    # Calculate discount percentage
    discount_percentage = ((data.Old_Price - data.Current_Price) / data.Old_Price) * 100

    # Model prediction
    prediction = model.predict(input_df)[0]
    confidence = max(model.predict_proba(input_df)[0])

    return {
        "product": data.Product_Name,
        "high_discount": bool(prediction),
        "discount_percentage": round(discount_percentage, 2),
        "confidence": round(confidence * 100, 2)  # percentage format
    }
