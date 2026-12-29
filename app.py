import os
from pathlib import Path

import joblib
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
ENV_FILE = APP_DIR / ".env"

# Minimum ETA value in minutes for prediction range calculations
MIN_ETA = 5.0

MINIMUM_ETA_MINUTES = 5.0  # Minimum ETA in minutes


def load_model_dir():
    """Load MODEL_DIR from the process environment or the project .env file."""
    model_dir = os.environ.get("MODEL_DIR")
    if model_dir is None and ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "MODEL_DIR":
                model_dir = value.strip().strip("\"'")
                break

    if model_dir is None:
        return APP_DIR / "model_assets"
    if not model_dir:
        raise ValueError("MODEL_DIR must not be empty.")

    path = Path(model_dir).expanduser()
    return path if path.is_absolute() else APP_DIR / path


EXPORT_DIR = load_model_dir()
REGRESSOR_PATH = EXPORT_DIR / "delivery_time_regressor.joblib"
CLASSIFIER_PATH = EXPORT_DIR / "late_order_classifier.joblib"
METADATA_PATH = EXPORT_DIR / "model_metadata.joblib"

# Global placeholders for loaded models
regressor = None
classifier = None
metadata = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the models and metadata once when the server starts."""
    global regressor, classifier, metadata
    try:
        regressor = joblib.load(REGRESSOR_PATH)
        classifier = joblib.load(CLASSIFIER_PATH)
        metadata = joblib.load(METADATA_PATH)
        print("Successfully loaded all models and metadata.")
    except Exception as e:
        raise RuntimeError(f"Error loading model assets: {str(e)}")
    yield

app = FastAPI(lifespan=lifespan)

class OrderInput(BaseModel):
    city: str = Field(..., json_schema_extra={"example": "Chennai"})
    cuisine: str = Field(..., json_schema_extra={"example": "South Indian"})
    distance_km: float = Field(..., gt=0, json_schema_extra={"example": 2.0})
    items_in_order: int = Field(..., gt=0, json_schema_extra={"example": 2})
    order_value_inr: float = Field(..., gt=0, json_schema_extra={"example": 380.0})
    prep_time_min: int = Field(..., gt=0, json_schema_extra={"example": 14})
    weather: str = Field(..., json_schema_extra={"example": "Clear"})
    traffic: str = Field(..., json_schema_extra={"example": "Low"})
    time_of_day: str = Field(..., json_schema_extra={"example": "Lunch"})
    is_weekend: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    rider_rating: float = Field(..., ge=1.0, le=5.0, json_schema_extra={"example": 4.6})
    promised_time_min: int = Field(..., gt=0, json_schema_extra={"example": 30})
    rider_active_orders: int = Field(..., ge=0, json_schema_extra={"example": 1})
    restaurant_rating: float = Field(..., ge=1.0, le=5.0, json_schema_extra={"example": 4.4})


class PredictionResponse(BaseModel):
    predicted_eta_minutes: int = Field(..., json_schema_extra={"example": 28})
    eta_range: list[int] = Field(..., json_schema_extra={"example": [25, 31]})
    is_predicted_late: int = Field(..., json_schema_extra={"example": 0})


@app.post(
    "/predict",
    summary="Predict Delivery ETA and Late Risk",
    response_model=PredictionResponse
)
def predict(order: OrderInput):
    if regressor is None or classifier is None or metadata is None:
        raise HTTPException(status_code=503, detail="Models are not initialized.")

    try:
        input_data = order.model_dump()
        feature_cols = metadata['feature_columns']
        traffic_map = metadata['traffic_map']

        traffic_key = input_data['traffic'].lower().strip()
        if traffic_key not in traffic_map:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown traffic value: {input_data['traffic']}. Allowed values: {list(traffic_map.keys())}"
            )

        prep_dict = {col: 0.0 for col in feature_cols}
        numeric_fields = (
            'distance_km', 'items_in_order', 'order_value_inr', 'prep_time_min',
            'is_weekend', 'rider_rating', 'promised_time_min',
            'rider_active_orders', 'restaurant_rating'
        )
        for field_name in numeric_fields:
            if field_name in prep_dict:
                prep_dict[field_name] = float(input_data[field_name])

        if 'traffic_score' in prep_dict:
            prep_dict['traffic_score'] = float(traffic_map[traffic_key])

        categorical_fields = {
            'weather': 'weather_',
            'traffic': 'traffic_',
            'time_of_day': 'time_of_day_',
            'city': 'city_',
            'cuisine': 'cuisine_',
        }
        for field_name, prefix in categorical_fields.items():
            category = str(input_data[field_name]).lower().strip()
            column_name = f"{prefix}{category}"
            if column_name in prep_dict:
                prep_dict[column_name] = 1.0

        order_df = pd.DataFrame([prep_dict], columns=feature_cols)

        eta = int(round(max(MIN_ETA, regressor.predict(order_df)[0])))
        late_warning = int(classifier.predict(order_df)[0])

        if eta < 30:
            miss = metadata['miss_under_30']
        elif eta <= 50:
            miss = metadata['miss_30_50']
        else:
            miss = metadata['miss_over_50']

        low = int(round(max(MIN_ETA, eta - miss)))
        high = int(round(eta + miss))

        return {
            'predicted_eta_minutes': eta,
            'eta_range': [low, high],
            'is_predicted_late': late_warning
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")