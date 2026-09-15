from fastapi import FastAPI, HTTPException
from joblib import load

import json
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Weather Intelligence API",
    description=(
        "Machine learning API for predicting future Climate Comfort Index "
        "and Weather Hazard Category for Sydney, NSW, Australia."
    ),
    version="1.0.0"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

cci_day1_model = load(MODEL_DIR / "cci_day1_model.joblib")
cci_day2_model = load(MODEL_DIR / "cci_day2_model.joblib")
cci_day3_model = load(MODEL_DIR / "cci_day3_model.joblib")

whc_model = load(MODEL_DIR / "whc_model.joblib")


# ============================================================
# CONSTANTS
# ============================================================

LATITUDE = -33.8688
LONGITUDE = 151.2093
TIMEZONE = "Australia/Sydney"

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"


CCI_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
    "month_sin",
    "month_cos",
]


WHC_FEATURES = [
    "precipitation",
    "wind_gusts_10m",
    "cloud_cover",
    "snowfall",
    "temperature_2m",
    "month_sin",
    "month_cos",
]


WHC_LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk",
    3: "Extreme Risk",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def validate_date(date_string: str) -> datetime:
    """
    Validate that the supplied date follows YYYY-MM-DD format.
    """

    try:
        return datetime.strptime(date_string, "%Y-%m-%d")

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid date format. Please use YYYY-MM-DD."
        )


def fetch_weather_data(
    date_string: str,
    variables: list[str]
) -> pd.DataFrame:
    """
    Retrieve hourly weather observations/forecasts for Sydney.

    Historical dates use the Open-Meteo Archive API.
    Recent/current/future dates use the Forecast API.
    """

    requested_date = validate_date(date_string).date()
    today = datetime.now().date()

    # Use archive data for historical dates.
    # Recent/current/future dates are handled by the forecast API.
    if requested_date < today - timedelta(days=5):
        api_url = ARCHIVE_API_URL
    else:
        api_url = FORECAST_API_URL

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": date_string,
        "end_date": date_string,
        "hourly": ",".join(variables),
        "timezone": TIMEZONE,
    }

    url = f"{api_url}?{urlencode(params)}"

    try:
        with urlopen(url, timeout=20) as response:
            data = json.load(response)

    except HTTPError as error:
        raise HTTPException(
            status_code=error.code,
            detail="Unable to retrieve weather data from Open-Meteo."
        )

    except URLError:
        raise HTTPException(
            status_code=503,
            detail="Open-Meteo service is currently unavailable."
        )

    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Open-Meteo request timed out."
        )

    if "hourly" not in data:
        raise HTTPException(
            status_code=404,
            detail="Weather data could not be found for the supplied date."
        )

    weather_df = pd.DataFrame(data["hourly"])

    if weather_df.empty:
        raise HTTPException(
            status_code=404,
            detail="No weather observations were available for the supplied date."
        )

    return weather_df


def add_month_features(
    df: pd.DataFrame,
    date_value: datetime
) -> pd.DataFrame:
    """
    Add cyclical month features using the same feature engineering
    approach used during model development.
    """

    month = date_value.month

    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    return df


def prepare_cci_features(date_string: str) -> pd.DataFrame:
    """
    Prepare one daily observation for the CCI models.

    Assignment aggregation:
    - Temperature: Daily Mean
    - Relative Humidity: Daily Mean
    - Wind Speed: Daily Mean
    - Cloud Cover: Daily Mean
    - Precipitation: Daily Total
    """

    date_value = validate_date(date_string)

    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "cloud_cover",
        "precipitation",
    ]

    hourly_df = fetch_weather_data(
        date_string,
        variables
    )

    daily_df = pd.DataFrame({
        "temperature_2m": [
            hourly_df["temperature_2m"].mean()
        ],
        "relative_humidity_2m": [
            hourly_df["relative_humidity_2m"].mean()
        ],
        "wind_speed_10m": [
            hourly_df["wind_speed_10m"].mean()
        ],
        "cloud_cover": [
            hourly_df["cloud_cover"].mean()
        ],
        "precipitation": [
            hourly_df["precipitation"].sum()
        ],
    })

    daily_df = add_month_features(
        daily_df,
        date_value
    )

    return daily_df[CCI_FEATURES]


def prepare_whc_features(date_string: str) -> pd.DataFrame:
    """
    Prepare one daily observation for the WHC model.

    Assignment aggregation:
    - Precipitation: Daily Total
    - Wind Gusts: Daily Maximum
    - Cloud Cover: Daily Mean
    - Snowfall: Daily Total
    - Temperature: Daily Mean
    """

    date_value = validate_date(date_string)

    variables = [
        "precipitation",
        "wind_gusts_10m",
        "cloud_cover",
        "snowfall",
        "temperature_2m",
    ]

    hourly_df = fetch_weather_data(
        date_string,
        variables
    )

    daily_df = pd.DataFrame({
        "precipitation": [
            hourly_df["precipitation"].sum()
        ],
        "wind_gusts_10m": [
            hourly_df["wind_gusts_10m"].max()
        ],
        "cloud_cover": [
            hourly_df["cloud_cover"].mean()
        ],
        "snowfall": [
            hourly_df["snowfall"].sum()
        ],
        "temperature_2m": [
            hourly_df["temperature_2m"].mean()
        ],
    })

    daily_df = add_month_features(
        daily_df,
        date_value
    )

    return daily_df[WHC_FEATURES]


def get_feature_importance(
    model,
    feature_names: list[str]
) -> dict:
    """
    Extract feature importance from the final estimator
    inside the trained sklearn pipeline.
    """

    estimator = model.steps[-1][1]

    importances = estimator.feature_importances_

    return {
        feature: round(float(importance), 4)
        for feature, importance in zip(
            feature_names,
            importances
        )
    }


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def read_root():
    return {
        "project": "Weather Intelligence API",
        "description": (
            "Machine learning services for predicting future "
            "Climate Comfort Index and Weather Hazard Category "
            "for Sydney, NSW, Australia."
        ),
        "version": "1.0.0",
        "github": (
            "https://github.com/ezgikemerr/"
            "36120-26SP-AT2-25510658-api"
        ),
        "prediction_targets": [
            "Climate Comfort Index (CCI)",
            "Weather Hazard Category (WHC)"
        ],
        "endpoints": [
            "/",
            "/health",
            "/predict/index/comfort_climate",
            "/predict/category/weather_hazard",
            "/model-metadata"
        ]
    }


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/health", status_code=200)
def healthcheck():
    return {
        "status": "healthy",
        "message": "Weather Intelligence API is running"
    }


# ============================================================
# CCI PREDICTION ENDPOINT
# ============================================================

@app.get("/predict/index/comfort_climate")
def predict_comfort_climate(date: str):
    """
    Predict Climate Comfort Index for the next 1, 2 and 3 days.
    """

    input_date = validate_date(date)

    features = prepare_cci_features(date)

    prediction_day1 = float(
        cci_day1_model.predict(features)[0]
    )

    prediction_day2 = float(
        cci_day2_model.predict(features)[0]
    )

    prediction_day3 = float(
        cci_day3_model.predict(features)[0]
    )

    target_date_day1 = (
        input_date + timedelta(days=1)
    ).strftime("%Y-%m-%d")

    target_date_day2 = (
        input_date + timedelta(days=2)
    ).strftime("%Y-%m-%d")

    target_date_day3 = (
        input_date + timedelta(days=3)
    ).strftime("%Y-%m-%d")

    return {
        "input_date": date,
        "predictions": {
            "comfort_climate": {
                target_date_day1: round(prediction_day1, 2),
                target_date_day2: round(prediction_day2, 2),
                target_date_day3: round(prediction_day3, 2)
            }
        }
    }


# ============================================================
# WHC PREDICTION ENDPOINT
# ============================================================

@app.get("/predict/category/weather_hazard")
def predict_weather_hazard(date: str):
    """
    Predict Weather Hazard Category exactly 7 days
    after the supplied date.
    """

    input_date = validate_date(date)

    features = prepare_whc_features(date)

    prediction = int(
        whc_model.predict(features)[0]
    )

    target_date = (
        input_date + timedelta(days=7)
    ).strftime("%Y-%m-%d")

    return {
        "input_date": date,
        "predictions": {
            "weather_hazard": {
                target_date: WHC_LABELS[prediction]
            }
        }
    }


# ============================================================
# MODEL METADATA ENDPOINT
# ============================================================

@app.get("/model-metadata")
def model_metadata():
    return [
        {
            "target_variable": "Climate Comfort Index (CCI)",
            "prediction_type": "Regression",
            "algorithm": "Random Forest Regressor",
            "forecast_horizons": [
                "+1 day",
                "+2 days",
                "+3 days"
            ],
            "features": CCI_FEATURES,
            "feature_importance": {
                "day_1": get_feature_importance(
                    cci_day1_model,
                    CCI_FEATURES
                ),
                "day_2": get_feature_importance(
                    cci_day2_model,
                    CCI_FEATURES
                ),
                "day_3": get_feature_importance(
                    cci_day3_model,
                    CCI_FEATURES
                )
            },
            "performance_metrics": {
                "day_1": {
                    "rmse": 8.75,
                    "mae": 6.59
                },
                "day_2": {
                    "rmse": 9.93,
                    "mae": 7.47
                },
                "day_3": {
                    "rmse": 10.11,
                    "mae": 7.55
                }
            }
        },
        {
            "target_variable": "Weather Hazard Category (WHC)",
            "prediction_type": "Multiclass Classification",
            "algorithm": "Random Forest Classifier",
            "forecast_horizon": "+7 days",
            "features": WHC_FEATURES,
            "classes": {
                "0": "Low Risk",
                "1": "Moderate Risk",
                "2": "High Risk",
                "3": "Extreme Risk"
            },
            "feature_importance": get_feature_importance(
                whc_model,
                WHC_FEATURES
            ),
            "performance_metrics": {
                "macro_f1": 0.2793,
                "balanced_accuracy": 0.2796,
                "accuracy": 0.5125
            }
        }
    ]