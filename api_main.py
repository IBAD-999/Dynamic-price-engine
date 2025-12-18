# FastAPI ko import karein - yeh hamara web framework hai
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import pickle
import json
from datetime import datetime, timedelta

# FastAPI app banayein
app = FastAPI(title="Dynamic Pricing API", 
              description="Demand Forecasting aur Price Elasticity ke liye APIs")

# -------------------------------
# DATA MODELS (Request/Response Structure)
# -------------------------------

# Forecast response ka structure define karein
class ForecastResponse(BaseModel):
    sku_id: str
    forecast: List[dict]
    elasticity: Optional[float] = None
    confidence_interval: Optional[List[float]] = None

# -------------------------------
# MOCK MODELS (Asli models ki jagah temporary)
# -------------------------------

class MockForecastModel:
    """Yeh temporary model hai, aap isko apne trained model se replace kar dena"""
    
    def predict(self, sku_id: str, days: int = 7):
        # Mock predictions banayein - asli project mein yahan aapka trained model aayega
        predictions = []
        start_date = datetime.now().date()
        
        for i in range(days):
            date = start_date + timedelta(days=i)
            # Different SKUs ke liye different predictions
            if sku_id == "123":
                demand = 50 + i * 2  # Slowly increasing trend
            elif sku_id == "456":
                demand = 30 + i * 1  # Slow growth
            else:
                demand = 20  # Default value
            
            predictions.append({
                "date": date.strftime("%Y-%m-%d"),
                "demand": demand
            })
        
        return predictions

class MockElasticityModel:
    """Yeh temporary elasticity model hai"""
    
    def get_elasticity(self, sku_id: str):
        # Different SKUs ke liye different elasticities
        elasticities = {
            "123": -1.2,
            "456": -0.8,
            "789": -2.1
        }
        
        elasticity = elasticities.get(sku_id, -1.5)
        
        # Confidence interval calculate karein
        confidence_interval = [
            elasticity - 0.3,  # Lower bound
            elasticity + 0.3   # Upper bound
        ]
        
        return elasticity, confidence_interval

# Model instances banayein
forecast_model = MockForecastModel()
elasticity_model = MockElasticityModel()

# -------------------------------
# API ENDPOINTS
# -------------------------------

@app.get("/")
def read_root():
    """Home page - API ko test karne ke liye"""
    return {"message": "Dynamic Pricing API is running!", "status": "success"}

@app.get("/api/forecast", response_model=ForecastResponse)
def get_forecast(sku_id: str, days: int = 7):
    """
    SKU ki future demand predict karein
    
    Parameters:
    - sku_id: Product ka unique ID (e.g., "123")
    - days: Kitne dino ka forecast chahiye (default: 7)
    
    Returns:
    - Forecasted demand for next 'days' days
    """
    
    try:
        # Model se prediction lein
        forecast_predictions = forecast_model.predict(sku_id, days)
        
        # Response banayein
        response = {
            "sku_id": sku_id,
            "forecast": forecast_predictions,
            "elasticity": None,
            "confidence_interval": None
        }
        
        return response
        
    except Exception as e:
        # Agar koi error aaye to usko handle karein
        return {"error": f"Prediction failed: {str(e)}", "sku_id": sku_id}

@app.get("/api/elasticity", response_model=ForecastResponse)
def get_elasticity(sku_id: str):
    """
    SKU ki price elasticity batayein
    
    Parameters:
    - sku_id: Product ka unique ID (e.g., "123")
    
    Returns:
    - Elasticity coefficient aur confidence interval
    """
    
    try:
        # Model se elasticity lein
        elasticity, confidence_interval = elasticity_model.get_elasticity(su_id)
        
        # Response banayein
        response = {
            "sku_id": sku_id,
            "forecast": [],
            "elasticity": elasticity,
            "confidence_interval": confidence_interval
        }
        
        return response
        
    except Exception as e:
        # Agar koi error aaye to usko handle karein
        return {"error": f"Elasticity calculation failed: {str(e)}", "sku_id": sku_id}

@app.get("/api/forecast_elasticity", response_model=ForecastResponse)
def get_forecast_with_elasticity(sku_id: str, days: int = 7):
    """
    Ek saath forecast aur elasticity dein
    
    Parameters:
    - sku_id: Product ka unique ID
    - days: Kitne dino ka forecast chahiye
    
    Returns:
    - Dono forecast aur elasticity ek saath
    """
    
    try:
        # Dono models se predictions lein
        forecast_predictions = forecast_model.predict(sku_id, days)
        elasticity, confidence_interval = elasticity_model.get_elasticity(sku_id)
        
        # Response banayein
        response = {
            "sku_id": sku_id,
            "forecast": forecast_predictions,
            "elasticity": elasticity,
            "confidence_interval": confidence_interval
        }
        
        return response
        
    except Exception as e:
        return {"error": f"API call failed: {str(e)}", "sku_id": sku_id}

# -------------------------------
# RUN THE API
# -------------------------------

if __name__ == "__main__":
    import uvicorn
    # Server start karein
    uvicorn.run(app, host="127.0.0.1", port=8000)