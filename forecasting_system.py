

import warnings
warnings.filterwarnings('ignore')

import re
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import pickle
import os
import logging
from flask_cors import CORS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_date(d):
    for fmt in ['%d-%m-%Y', '%m/%d/%Y', '%d/%m/%Y']:
        try:
            return pd.to_datetime(d, format=fmt)
        except:
            pass
    return pd.NaT


def load_data_from_pdf_text(filepath: str) -> pd.DataFrame:
    """Parse raw text extracted from the PDF into a clean DataFrame."""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    records = []
    for line in lines:
        line = line.strip()
        if not line or any(h in line for h in ['State', 'Date', 'Total', 'Category']):
            continue
        line_clean = re.sub(r'[(),]', '', line)
        m = re.match(r'^(.+?)\s+(\d[\d/\-]+\d)\s+([\d\s]+)\s+(\w+)\s*$', line_clean)
        if m:
            state = m.group(1).strip()
            date_str = m.group(2).strip()
            sales = m.group(3).replace(' ', '').strip()
            try:
                records.append({'state': state, 'date_str': date_str, 'sales': int(sales)})
            except:
                pass

    df = pd.DataFrame(records)
    df['date'] = df['date_str'].apply(parse_date)
    df = df.dropna(subset=['date']).drop(columns=['date_str'])
    df = df.sort_values(['state', 'date']).reset_index(drop=True)
    logger.info(f"Loaded {len(df)} records | {df['state'].nunique()} states | "
                f"{df['date'].min().date()} → {df['date'].max().date()}")
    return df



def preprocess_state(df_state: pd.DataFrame) -> pd.DataFrame:
    """Resample to weekly, fill gaps, engineer features."""
    df = df_state.set_index('date')[['sales']].copy()
    df = df.resample('W').mean()
    df['sales'] = df['sales'].interpolate(method='linear').ffill().bfill()

    for lag in [1, 7, 30]:
        df[f'lag_{lag}'] = df['sales'].shift(lag)

    df['rolling_mean_4'] = df['sales'].shift(1).rolling(4).mean()
    df['rolling_std_4'] = df['sales'].shift(1).rolling(4).std()
    df['rolling_mean_8'] = df['sales'].shift(1).rolling(8).mean()

    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['year'] = df.index.year
    df['week_of_year'] = df.index.isocalendar().week.astype(int)

    us_holiday_months_days = {
        (1, 1), (7, 4), (11, 11), (12, 25), (12, 31)
    }
    df['is_holiday'] = df.index.map(
        lambda d: 1 if (d.month, d.day) in us_holiday_months_days else 0
    )

    df = df.dropna()
    return df


def train_test_split_ts(df: pd.DataFrame, forecast_weeks: int = 8):
    """Time-series aware split - last N weeks as test."""
    split_idx = len(df) - forecast_weeks
    if split_idx < 20:
        split_idx = max(10, len(df) // 2)
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train_arima(train_series: pd.Series, forecast_steps: int) -> dict:
    """SARIMA model with auto-order selection."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller

    result = adfuller(train_series.dropna())
    d = 0 if result[1] < 0.05 else 1

    best_aic = np.inf
    best_order = (1, d, 1)
    best_seasonal = (1, 1, 0, 52)

    for p in range(0, 3):
        for q in range(0, 3):
            try:
                model = SARIMAX(
                    train_series,
                    order=(p, d, q),
                    seasonal_order=(1, 1, 0, 52),
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                fit = model.fit(disp=False, maxiter=100)
                if fit.aic < best_aic:
                    best_aic = fit.aic
                    best_order = (p, d, q)
            except:
                pass

    model = SARIMAX(
        train_series,
        order=best_order,
        seasonal_order=best_seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fit = model.fit(disp=False, maxiter=200)
    forecast = fit.forecast(steps=forecast_steps)
    return {'model': fit, 'forecast': forecast.values, 'order': best_order}


def train_prophet(train_df: pd.DataFrame, forecast_steps: int) -> dict:
    """Facebook Prophet with seasonality."""
    from prophet import Prophet

    prophet_df = train_df[['sales']].reset_index()
    prophet_df.columns = ['ds', 'y']
    prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_steps, freq='W')
    forecast = model.predict(future)
    future_fc = forecast.tail(forecast_steps)['yhat'].values
    return {'model': model, 'forecast': future_fc}


def train_xgboost(train_df: pd.DataFrame, test_df: pd.DataFrame,
                  forecast_steps: int) -> dict:
    """XGBoost with lag and rolling features."""
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler

    feature_cols = [c for c in train_df.columns if c != 'sales']

    X_train = train_df[feature_cols].values
    y_train = train_df['sales'].values

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train_sc, y_train)

    all_data = pd.concat([train_df, test_df]) if len(test_df) > 0 else train_df
    if len(test_df) > 0:
        X_test = test_df[feature_cols].values
        X_test_sc = scaler.transform(X_test)
        forecast = model.predict(X_test_sc[:forecast_steps])
    else:
        forecast = np.full(forecast_steps, y_train[-1])

    return {'model': model, 'scaler': scaler, 'feature_cols': feature_cols,
            'forecast': forecast}


def train_lstm(train_series: pd.Series, forecast_steps: int) -> dict:
    """LSTM deep learning model."""
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
        tf.get_logger().setLevel('ERROR')

        scaler = MinMaxScaler()
        data = scaler.fit_transform(train_series.values.reshape(-1, 1))

        look_back = min(12, len(data) // 4)

        def create_sequences(data, look_back):
            X, y = [], []
            for i in range(look_back, len(data)):
                X.append(data[i - look_back:i, 0])
                y.append(data[i, 0])
            return np.array(X), np.array(y)

        X, y = create_sequences(data, look_back)
        if len(X) == 0:
            return {'model': None, 'forecast': np.full(forecast_steps, train_series.iloc[-1])}

        X = X.reshape(X.shape[0], X.shape[1], 1)

        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(look_back, 1)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X, y, epochs=50, batch_size=16, verbose=0,
                  validation_split=0.1, callbacks=[
                      tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
                  ])

        last_seq = data[-look_back:].flatten()
        forecasts = []
        for _ in range(forecast_steps):
            inp = last_seq[-look_back:].reshape(1, look_back, 1)
            pred = model.predict(inp, verbose=0)[0, 0]
            forecasts.append(pred)
            last_seq = np.append(last_seq, pred)

        forecasts = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()
        return {'model': model, 'scaler': scaler, 'look_back': look_back,
                'forecast': forecasts}
    except Exception as e:
        logger.warning(f"LSTM failed: {e}")
        return {'model': None, 'forecast': np.full(forecast_steps, train_series.iloc[-1])}




def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute MAE, RMSE, MAPE."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    n = min(len(actual), len(predicted))
    if n == 0:
        return {'mae': np.inf, 'rmse': np.inf, 'mape': np.inf}
    actual, predicted = actual[:n], predicted[:n]
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-10))) * 100
    return {'mae': float(mae), 'rmse': float(rmse), 'mape': float(mape)}


def train_state(state: str, df_all: pd.DataFrame,
                forecast_weeks: int = 8, models_dir: str = 'models') -> dict:
    """Full pipeline for one state: preprocess → train 4 models → select best."""
    os.makedirs(models_dir, exist_ok=True)

    df_state = df_all[df_all['state'] == state].copy()
    df_feat = preprocess_state(df_state)

    if len(df_feat) < 30:
        logger.warning(f"{state}: insufficient data ({len(df_feat)} rows)")
        return None

    train_df, test_df = train_test_split_ts(df_feat, forecast_weeks)
    train_series = train_df['sales']
    test_series = test_df['sales']
    n_test = len(test_df)

    results = {}
    logger.info(f"  [{state}] Training ARIMA …")
    try:
        arima_res = train_arima(train_series, n_test or forecast_weeks)
        fc = arima_res['forecast'][:n_test] if n_test else arima_res['forecast']
        results['arima'] = {**arima_res,
                            'metrics': evaluate_forecast(test_series.values, fc),
                            'fc_test': fc}
    except Exception as e:
        logger.warning(f"  [{state}] ARIMA failed: {e}")

    logger.info(f"  [{state}] Training Prophet …")
    try:
        prophet_res = train_prophet(train_df, n_test or forecast_weeks)
        fc = prophet_res['forecast'][:n_test] if n_test else prophet_res['forecast']
        results['prophet'] = {**prophet_res,
                              'metrics': evaluate_forecast(test_series.values, fc),
                              'fc_test': fc}
    except Exception as e:
        logger.warning(f"  [{state}] Prophet failed: {e}")

    logger.info(f"  [{state}] Training XGBoost …")
    try:
        xgb_res = train_xgboost(train_df, test_df, n_test or forecast_weeks)
        fc = xgb_res['forecast'][:n_test] if n_test else xgb_res['forecast']
        results['xgboost'] = {**xgb_res,
                              'metrics': evaluate_forecast(test_series.values, fc),
                              'fc_test': fc}
    except Exception as e:
        logger.warning(f"  [{state}] XGBoost failed: {e}")

    logger.info(f"  [{state}] Training LSTM …")
    try:
        lstm_res = train_lstm(train_series, n_test or forecast_weeks)
        fc = lstm_res['forecast'][:n_test] if n_test else lstm_res['forecast']
        results['lstm'] = {**lstm_res,
                           'metrics': evaluate_forecast(test_series.values, fc),
                           'fc_test': fc}
    except Exception as e:
        logger.warning(f"  [{state}] LSTM failed: {e}")

    best_model_name = min(results, key=lambda k: results[k]['metrics']['mape'])
    best_metrics = results[best_model_name]['metrics']
    logger.info(f"  [{state}] Best model: {best_model_name.upper()} "
                f"(MAPE={best_metrics['mape']:.2f}%)")

    df_full_feat = preprocess_state(df_state)
    full_series = df_full_feat['sales']

    if best_model_name == 'arima':
        final_fc = train_arima(full_series, forecast_weeks)['forecast']
    elif best_model_name == 'prophet':
        final_fc = train_prophet(df_full_feat, forecast_weeks)['forecast']
    elif best_model_name == 'xgboost':
        final_fc = train_xgboost(df_full_feat, pd.DataFrame(), forecast_weeks)['forecast']
    else:
        final_fc = train_lstm(full_series, forecast_weeks)['forecast']

    last_date = df_full_feat.index[-1]
    future_dates = [last_date + timedelta(weeks=i + 1) for i in range(forecast_weeks)]

    state_result = {
        'state': state,
        'best_model': best_model_name,
        'metrics': {k: v['metrics'] for k, v in results.items()},
        'forecast': {
            'dates': [d.strftime('%Y-%m-%d') for d in future_dates],
            'values': [round(float(v), 2) for v in np.maximum(final_fc, 0)],
            'unit': 'USD'
        },
        'data_points': len(df_full_feat),
        'last_date': last_date.strftime('%Y-%m-%d')
    }

    with open(f'{models_dir}/{state.replace(" ", "_")}_result.json', 'w') as f:
        json.dump(state_result, f, indent=2)

    return state_result

def run_full_training(data_file: str, models_dir: str = 'models',
                      states: list = None, forecast_weeks: int = 8) -> dict:
    df = load_data_from_pdf_text(data_file)

    if states is None:
        states = sorted(df['state'].unique())

    all_results = {}
    for i, state in enumerate(states):
        logger.info(f"\n[{i+1}/{len(states)}] Processing: {state}")
        try:
            result = train_state(state, df, forecast_weeks, models_dir)
            if result:
                all_results[state] = result
        except Exception as e:
            logger.error(f"  [{state}] Failed: {e}")

    summary = {
        'trained_at': datetime.now().isoformat(),
        'total_states': len(all_results),
        'forecast_weeks': forecast_weeks,
        'model_performance': {
            state: {
                'best_model': r['best_model'],
                'best_mape': r['metrics'][r['best_model']]['mape']
            }
            for state, r in all_results.items()
        }
    }

    with open(f'{models_dir}/training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n✅ Training complete: {len(all_results)} states")
    return all_results


def create_app(models_dir: str = 'models'):
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    CORS(app)

    def load_result(state: str):
        path = f'{models_dir}/{state.replace(" ", "_")}_result.json'
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat()})

    @app.route('/states', methods=['GET'])
    def list_states():
        """List all states with trained models."""
        files = [f for f in os.listdir(models_dir) if f.endswith('_result.json')]
        states = [f.replace('_result.json', '').replace('_', ' ') for f in files]
        return jsonify({'states': sorted(states), 'count': len(states)})

    @app.route('/forecast/<state>', methods=['GET'])
    def get_forecast(state):
        """
        GET /forecast/<state>
        Query params:
          weeks (int): number of weeks to return (default: 8, max: 8)
        Returns forecast dates and values for the given state.
        """
        result = load_result(state)
        if result is None:
            return jsonify({'error': f'No forecast available for state: {state}'}), 404

        weeks = min(int(request.args.get('weeks', 8)), 8)
        forecast = result['forecast']
        return jsonify({
            'state': state,
            'best_model': result['best_model'],
            'forecast_weeks': weeks,
            'forecast': {
                'dates': forecast['dates'][:weeks],
                'values': forecast['values'][:weeks],
                'unit': forecast['unit']
            },
            'model_metrics': result['metrics'],
            'data_summary': {
                'training_points': result['data_points'],
                'last_training_date': result['last_date']
            }
        })

    @app.route('/forecast', methods=['GET'])
    def get_all_forecasts():
        """
        GET /forecast
        Query params:
          states (comma-separated list, optional)
          weeks (int, default 8)
        Returns forecasts for all or specified states.
        """
        weeks = min(int(request.args.get('weeks', 8)), 8)
        requested = request.args.get('states', '')
        if requested:
            state_list = [s.strip() for s in requested.split(',')]
        else:
            files = [f for f in os.listdir(models_dir) if f.endswith('_result.json')]
            state_list = [f.replace('_result.json', '').replace('_', ' ') for f in files]

        forecasts = {}
        for state in state_list:
            result = load_result(state)
            if result:
                fc = result['forecast']
                forecasts[state] = {
                    'best_model': result['best_model'],
                    'dates': fc['dates'][:weeks],
                    'values': fc['values'][:weeks]
                }

        return jsonify({
            'forecast_weeks': weeks,
            'unit': 'USD',
            'forecasts': forecasts
        })

    @app.route('/models/summary', methods=['GET'])
    def model_summary():
        """Overview of best model selected per state and performance."""
        summary_path = f'{models_dir}/training_summary.json'
        if not os.path.exists(summary_path):
            return jsonify({'error': 'Training summary not found'}), 404
        with open(summary_path) as f:
            summary = json.load(f)
        return jsonify(summary)

    @app.route('/models/compare/<state>', methods=['GET'])
    def compare_models(state):
        """Compare all 4 model metrics for a state."""
        result = load_result(state)
        if result is None:
            return jsonify({'error': f'No data for state: {state}'}), 404
        return jsonify({
            'state': state,
            'best_model': result['best_model'],
            'model_comparison': result['metrics']
        })

    return app



if __name__ == '__main__':
    import sys

    DATA_FILE = 'raw_data.txt'
    MODELS_DIR = 'models'
    FORECAST_WEEKS = 8

    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        states = sys.argv[2:] if len(sys.argv) > 2 else None
        run_full_training(DATA_FILE, MODELS_DIR, states, FORECAST_WEEKS)
    else:
        if not os.path.exists(MODELS_DIR) or not any(
            f.endswith('_result.json') for f in os.listdir(MODELS_DIR)
        ):
            logger.info("No trained models found. Running training first...")
            run_full_training(DATA_FILE, MODELS_DIR, forecast_weeks=FORECAST_WEEKS)

        app = create_app(MODELS_DIR)
        logger.info("\n🚀 Starting Forecasting API on http://0.0.0.0:3000")
        logger.info("Endpoints:")
        logger.info("  GET /health")
        logger.info("  GET /states")
        logger.info("  GET /forecast/<state>?weeks=8")
        logger.info("  GET /forecast?states=California,Texas&weeks=8")
        logger.info("  GET /models/summary")
        logger.info("  GET /models/compare/<state>")
        app.run(host='0.0.0.0', port=3000, debug=False)



