# 📈 End-to-End Time Series Forecasting System

A production-ready forecasting pipeline that predicts the **next 8 weeks of beverage sales for US states** using multiple machine learning and deep learning models.

The system automatically trains and evaluates all models, selects the best performer based on validation metrics, and exposes forecasts through a lightweight REST API.

---

## ✨ Features

* Forecast weekly beverage sales for **41 US states**
* Supports **4 forecasting models**

  * ARIMA / SARIMA
  * Prophet
  * XGBoost
  * LSTM
* Automatic model comparison & best-model selection
* REST API for real-time predictions
* Feature engineering pipeline for time-series learning
* Validation metrics with detailed performance reports
* Auto-generated model artifacts and summaries

---

# 📂 Project Structure

```bash
forecasting_system/
├── forecasting_system.py     
├── raw_data.txt             
├── requirements.txt           
├── models/                    
│   ├── California_result.json
│   ├── Texas_result.json
│   └── training_summary.json
└── README.md
```

---

# ⚙️ Installation

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🚀 Usage

## Train models for all states

```bash
python forecasting_system.py train
```

## Train selected states only

```bash
python forecasting_system.py train California Texas "New York"
```

## Start the API server

```bash
python forecasting_system.py
```

If trained models are not found, the system automatically starts training before launching the API.

---

# 🌐 API Endpoints

## Health Check

```http
GET /health
```

### Response

```json
{
  "status": "ok",
  "timestamp": "2026-05-07T12:00:00"
}
```

---

## List Available States

```http
GET /states
```

### Response

```json
{
  "states": ["Alabama", "Arizona", "California"],
  "count": 41
}
```

---

## Forecast for a Single State

```http
GET /forecast/California
GET /forecast/California?weeks=4
```

### Response

```json
{
  "state": "California",
  "best_model": "lstm",
  "forecast_weeks": 8,
  "forecast": {
    "dates": [
      "2023-12-10",
      "2023-12-17"
    ],
    "values": [
      869686592.0,
      872193440.0
    ],
    "unit": "USD"
  },
  "model_metrics": {
    "arima": {
      "mae": 0.0,
      "rmse": 0.0,
      "mape": 0.0
    },
    "prophet": {},
    "xgboost": {},
    "lstm": {
      "mae": 0.0,
      "rmse": 0.0,
      "mape": 3.17
    }
  }
}
```

---

## Forecast Multiple States

```http
GET /forecast
GET /forecast?states=California,Texas,Florida&weeks=8
```

---

## Training Summary

```http
GET /models/summary
```

---

## Compare Models for a State

```http
GET /models/compare/Texas
```

---

# 🧠 Forecasting Models

| Model              | Purpose                                                        |
| ------------------ | -------------------------------------------------------------- |
| **ARIMA / SARIMA** | Statistical forecasting with trend & seasonality handling      |
| **Prophet**        | Time-series forecasting with changepoint and holiday detection |
| **XGBoost**        | Gradient boosting using engineered temporal features           |
| **LSTM**           | Deep learning sequence model for complex temporal patterns     |

---

# 🔧 Feature Engineering

The system generates multiple time-aware features to improve forecasting accuracy:

### Lag Features

* Previous week (`t-1`)
* Weekly lag (`t-7`)
* Monthly lag (`t-30`)

### Rolling Statistics

* 4-week rolling mean & standard deviation
* 8-week rolling mean & standard deviation

### Calendar Features

* Month
* Quarter
* Year
* Week of year
* Day of week

### Holiday Awareness

* US federal holiday proximity flag

---

# 📊 Dataset

| Attribute           | Details                                            |
| ------------------- | -------------------------------------------------- |
| **Source**          | Beverage sales dataset (Excel → PDF → parsed text) |
| **Coverage**        | January 2019 – December 2023                       |
| **Frequency**       | Weekly                                             |
| **States**          | 41 US states                                       |
| **Target Variable** | Weekly beverage sales (USD)                        |

---

# 📉 Model Evaluation

Each model is validated using the final **8 weeks** of historical data.

### Metrics Used

| Metric   | Description                                       |
| -------- | ------------------------------------------------- |
| **MAPE** | Mean Absolute Percentage Error *(primary metric)* |
| **MAE**  | Mean Absolute Error                               |
| **RMSE** | Root Mean Square Error                            |

The model with the **lowest MAPE** is automatically selected as the production forecasting model.

---

# 📌 Example Results

| State      | Best Model | MAPE  |
| ---------- | ---------- | ----- |
| California | LSTM       | 3.17% |
| Texas      | LSTM       | 1.59% |
| New York   | LSTM       | 1.72% |

---

# 🛠 Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* TensorFlow / Keras
* Statsmodels
* Prophet
* Flask / FastAPI *(depending on implementation)*

---

# 🔮 Future Improvements

* Docker support
* CI/CD pipeline
* Model retraining scheduler
* Interactive dashboard
* Cloud deployment
* Drift detection & monitoring
* Multi-product forecasting

---

# 📄 License

This project is intended for educational and research purposes.
