# ADVML AT2 – Weather Prediction FastAPI
---
# Author

**Ezgi Kemer Alp**  
Student ID: **25510658**

Advanced Machine Learning – Assignment 2  
University of Technology Sydney (UTS)
---
This repository contains the FastAPI deployment component developed for Advanced Machine Learning Assignment 2.

The API provides machine learning predictions for two weather-based applications:

1. **Comfort Climate Index (CCI) Forecasting** – predicts future CCI values for Day 1, Day 2, and Day 3.
2. **Weather Hazard Classification (WHC)** – predicts the weather hazard risk category exactly 7 days ahead.

The application loads the trained machine learning models produced during the experimentation stage and uses weather data retrieved from Open-Meteo to generate predictions.

---

# Quick Start

## 1. Clone the Repository

Clone the API repository from GitHub:

```bash
git clone https://github.com/ezgikemerr/36120-26SP-AT2-25510658-api.git
```

Move into the API project directory:

```bash
cd 36120-26SP-AT2-25510658-api
```


---

## 2. Python Version

The project uses Python 3.12.

The Docker environment uses:

```text
Python 3.12.13
```

---

## 3. Install uv

This project uses **uv** for Python environment and dependency management.

If `uv` is not already installed:

```bash
pip install uv
```

---

## 4. Install Project Dependencies

From inside the directory, run:

```bash
uv sync
```

The project dependencies are defined in `pyproject.toml` and locked using `uv.lock`.

The main runtime dependencies are:

```text
fastapi[standard]==0.139.0
joblib==1.5.3
pandas==2.2.2
scikit-learn==1.6.1
uvicorn==0.50.0
```

---

## 5. Run the API Locally

For local development, start the FastAPI application from the file directory:

```bash
uv run fastapi dev app/main.py
```

The FastAPI development server will start locally and automatically reload when changes are made to the application code.

The API will be available at:

```text
http://127.0.0.1:8000
```

---

## 6. Open the Interactive API Documentation

FastAPI automatically provides interactive Swagger documentation.

After starting the API, open:

```text
http://127.0.0.1:8000/docs
```

The Swagger interface can be used to inspect and test the available API endpoints directly from the browser.

Alternative ReDoc documentation is available at:

```text
http://127.0.0.1:8000/redoc
```

---

# Running with Docker

The repository includes a `Dockerfile` for containerising the FastAPI application.

The Docker image uses:

```text
python:3.12.13-slim
```

## 1. Build the Docker Image

From inside the `36120-26SP-AT2-25510658-api` directory:

```bash
docker build -t weather-intelligence-api .
```

## 2. Run the Docker Container

Run the container and map port `8000`:

```bash
docker run -p 8000:8000 weather-intelligence-api
```

The API will then be available at:

```text
http://localhost:8000
```

Swagger documentation will be available at:

```text
http://localhost:8000/docs
```

The Docker container starts the application using Uvicorn:

```text
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

# API Endpoints

The application provides endpoints for service monitoring, weather prediction, and model information.

## Root Endpoint

```text
GET /
```

Provides the root response and confirms that the FastAPI application is accessible.

---

## Health Check

```text
GET /health
```

Checks whether the API is running correctly.

This endpoint can also be used for deployment and service monitoring.

---

## Comfort Climate Prediction

```text
GET /predict/index/comfort_climate
```

Generates future Comfort Climate Index predictions.

The endpoint returns predictions for:

- Day 1
- Day 2
- Day 3

Each forecasting horizon uses its own trained Random Forest regression model.

---

## Weather Hazard Prediction

```text
GET /predict/category/weather_hazard
```

Generates a Weather Hazard Classification prediction exactly **7 days ahead**.

The model predicts one of four weather-risk categories:

```text
0 → Low Risk
1 → Moderate Risk
2 → High Risk
3 → Extreme Risk
```

The prediction is generated using the trained Random Forest classification model.

---

## Model Metadata

```text
GET /model-metadata
```

Returns metadata about the trained machine learning models used by the API.

The endpoint provides information about the deployed models, including model performance and feature importance information.

---

# How the API Works

The API connects the experimental machine learning workflow with a deployable prediction service.

The general prediction workflow is:

```text
API Request
     ↓
Open-Meteo Weather Data
     ↓
Weather Data Retrieval
     ↓
Daily Weather Preparation
     ↓
Feature Engineering
     ↓
Trained Model
     ↓
Machine Learning Prediction
     ↓
API Response
```

Weather observations are prepared using the same feature structure used during model development before being passed to the trained machine learning pipelines.

This helps maintain consistency between model training and API inference.

---

# Weather Data

The API retrieves weather information using **Open-Meteo**.

Weather variables required by the trained CCI and WHC models are retrieved and transformed into daily observations before model inference.

The API reproduces the feature structure expected by the saved machine learning models.

---

# Machine Learning Models

The API contains four trained machine learning models:

```text
models/
├── comfort_climate/
└── weather_hazard/
```

Three models are used for CCI regression and one model is used for WHC classification.

---

## Comfort Climate Index Models

Three separate Random Forest regression models are used:

- CCI Day 1 prediction
- CCI Day 2 prediction
- CCI Day 3 prediction

The final experimental test performance was:

| Forecast Horizon | Test RMSE | Test MAE |
|---|---:|---:|
| Day 1 | 8.75 | 6.59 |
| Day 2 | 9.93 | 7.47 |
| Day 3 | 10.11 | 7.55 |

The three models allow the API to provide separate predictions for each forecasting horizon.

The Day 1 model achieved the strongest test performance, while prediction error gradually increased for Day 2 and Day 3.

---

## CCI Model Features

The CCI regression models use:

```text
temperature_2m
relative_humidity_2m
wind_speed_10m
cloud_cover
precipitation
month_sin
month_cos
```

The `month_sin` and `month_cos` features represent annual seasonality.

---

## Weather Hazard Classification Model

A Random Forest Classifier is used to predict the weather hazard category exactly 7 days ahead.

The model produces four possible risk categories:

- Low Risk
- Moderate Risk
- High Risk
- Extreme Risk

Final experimental test performance:

| Metric | Score |
|---|---:|
| Macro F1 | 0.2793 |
| Balanced Accuracy | 0.2796 |
| Accuracy | 0.5125 |

The Random Forest model improved on the Dummy baseline used during experimentation.

However, the historical modelling dataset contains very few High Risk and Extreme Risk observations. Therefore, the model performs substantially better for the majority Low and Moderate Risk classes than for the severe minority classes.

The WHC prediction should therefore be interpreted as **decision-support information rather than a standalone system for critical weather-risk decisions**.

---

## WHC Model Features

The Weather Hazard Classification model uses:

```text
precipitation
wind_gusts_10m
cloud_cover
snowfall
temperature_2m
month_sin
month_cos
```

The same feature structure used during model training is reproduced by the API before inference.

---

# Model Interpretation

Feature importance information is available through the trained tree-based models.

For the final WHC model:

| Feature | Importance |
|---|---:|
| wind_gusts_10m | 0.2417 |
| temperature_2m | 0.2405 |
| cloud_cover | 0.2019 |
| precipitation | 0.1337 |
| month_sin | 0.1050 |
| month_cos | 0.0773 |
| snowfall | 0.0000 |

Wind gusts and temperature received the highest feature importance values in the final WHC model.

Snowfall showed no variation in the historical modelling dataset and therefore received a feature importance of `0.0000`.

Feature importance represents how the fitted Random Forest model uses the predictors and should not be interpreted as evidence of a causal relationship.

---

# Project Structure

The deployment repository follows the following structure:

```text
36120-26SP-AT2-25510658-api/
│
└── 
    │
    ├── app/
    │   └── main.py
    │       <- FastAPI application, weather retrieval,
    │          feature preparation and prediction endpoints
    │
    ├── models/
    │   ├── comfort_climate/
    │   │   <- CCI Day 1, Day 2 and Day 3 models
    │   │
    │   └── weather_hazard/
    │       <- WHC Day 7 classification model
    │
    ├── .python-version
    │   <- Python version configuration
    │
    ├── Dockerfile
    │   <- Docker configuration for the API
    │
    ├── pyproject.toml
    │   <- Project metadata and dependencies
    │
    ├── README.md
    │   <- Deployment and usage documentation
    │
    ├── requirements.txt
    │   <- Runtime dependency list
    │
    └── uv.lock
        <- Locked dependency environment
```

---

# Dependency Management

The API primarily uses **uv**, `pyproject.toml`, and `uv.lock` for dependency management.

The runtime dependencies defined in `pyproject.toml` include:

```text
fastapi[standard]==0.139.0
joblib==1.5.3
pandas==2.2.2
scikit-learn==1.6.1
uvicorn==0.50.0
```

A `requirements.txt` file containing the main runtime dependencies is also included in the repository.

For local development and Docker builds, the primary dependency management workflow uses `uv`.

---

# Docker Configuration

The Docker image is based on:

```text
python:3.12.13-slim
```

During the Docker build process:

1. `/app` is created as the working directory.
2. `uv` is copied into the Docker image.
3. `pyproject.toml` and `uv.lock` are copied.
4. Locked dependencies are installed using:

```bash
uv sync --frozen --no-dev
```

5. The FastAPI `app/` directory is copied.
6. The trained `models/` directory is copied.
7. Port `8000` is exposed.
8. The application is started using Uvicorn.

The container start command is:

```text
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

This allows the API and its trained machine learning models to run within a reproducible container environment.

---

# Testing the API

The easiest way to test the API locally is through the automatically generated Swagger interface:

```text
http://127.0.0.1:8000/docs
```

A recommended testing sequence is:

1. Start the API using:

```bash
uv run fastapi dev app/main.py
```

2. Open the Swagger documentation.
3. Test the root endpoint.
4. Test `/health`.
5. Test `/predict/index/comfort_climate`.
6. Test `/predict/category/weather_hazard`.
7. Test `/model-metadata`.
8. Confirm that the endpoints return successful responses.

The same endpoints can also be tested after starting the application through Docker.

---

# Render Deployment

The FastAPI application is designed to be deployed on **Render** as the production deployment component of the assignment.

The deployment uses the application and trained model artefacts contained in this repository.

Once deployed, the production API and interactive documentation will be available at:

```text
Live API:
<RENDER-URL>

Swagger Documentation:
<RENDER-URL>/docs
```

The Render URL should be added here after the final deployment has been completed and tested.

The deployed service should provide access to:

```text
/
 /health
 /predict/index/comfort_climate
 /predict/category/weather_hazard
 /model-metadata
```

The production deployment should be tested after deployment to confirm that the trained models load correctly and all prediction endpoints return successful responses.

---

# Relationship to the Experiment Repository

The machine learning experimentation and deployment components are maintained separately.

## Experiment Repository

The experiment repository contains:

- Weather data acquisition
- Exploratory data analysis
- Data preparation
- Feature engineering
- Target construction
- Chronological data splitting
- Random Forest experiments
- Hyperparameter comparison
- Dummy baseline comparison
- Model evaluation
- Model interpretation
- Final trained model generation

## API Repository

This repository contains:

- FastAPI application
- Saved trained models
- Open-Meteo weather retrieval for inference
- Production feature preparation
- CCI prediction endpoints
- WHC prediction endpoint
- Model metadata
- Docker configuration
- Deployment configuration and instructions

Separating experimentation from deployment keeps model development independent from the production inference layer.

---

# Limitations

The API inherits the limitations identified during machine learning experimentation.

For the CCI regression models, prediction error increases as the forecasting horizon becomes longer.

For the WHC classification model, severe class imbalance remains an important limitation. High Risk and Extreme Risk observations are rare in the historical modelling data, resulting in weaker performance for these classes.

Weather Hazard predictions should therefore not be used as the sole basis for critical safety or operational decisions.

Instead, WHC predictions may be used as a **decision-support tool alongside additional weather information and monitoring**.

---

