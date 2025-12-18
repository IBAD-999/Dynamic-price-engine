import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

#Data Load from csv sales_data
df = pd.read_csv('sales_data.csv')
df['date'] = pd.to_datetime(df['date'])

# SKU 123 ka data alag karein
sku123 = df[df['sku_id']==123].copy()
sku123 = sku123.set_index('date')

# 'demand' column ko use karenge forecasting ke liye
demand_data = sku123[['demand']]

# Data ko train aur test mein split kr rhy hn
train_size = int(len(demand_data)-30)
train_data = demand_data.iloc[:train_size]
test_data = demand_data.iloc[train_size:]

print(f'Total data point: {len(demand_data)}')
print(f'Train data point: {len(train_data)}')
print(f'Test data point: {len(test_data)}')
print("="*50)

# ==================== ARIMA MODEL ====================
print("ARIMA MODEL RUNNING...")
print('-'*30)

# Auto ARIMA model banayein
arima_model = auto_arima(train_data['demand'],
                         seasonal=True,
                         m=7,
                         stepwise=True,
                         trace=True,
                         suppress_warnings=True)

# Forecast karein
arima_forecast, arima_conf_int = arima_model.predict(n_periods=len(test_data), return_conf_int=True)

# Performance check karein
arima_mae = mean_absolute_error(test_data['demand'], arima_forecast)
arima_rmse = np.sqrt(mean_squared_error(test_data['demand'],arima_forecast))
arima_mape = np.mean(np.abs((test_data['demand']-arima_forecast)/test_data['demand'])) * 100

print(f"ARIMA MAE: {arima_mae:.2f}")
print(f"ARIMA RMSE: {arima_rmse:.2f}")
print(f"ARIMA MAPE: {arima_mape:.2f}%")
print("=" * 50)

# ==================== PROPHET MODEL ====================
print("PROPHET MODEL RUNNING...")
print("-" * 30)

# Data ko Prophet ke format mein laana
prophet_data = train_data.reset_index()
prophet_data = prophet_data[['date','demand']]
prophet_data.columns = ['ds','y']

# Prophet model creation
prophet_model = Prophet(daily_seasonality=True,weekly_seasonality=True,yearly_seasonality=True)
prophet_model.fit(prophet_data)

# Future dataframe banayein
future = prophet_model.make_future_dataframe(periods=len(test_data))
prophet_forecast_full = prophet_model.predict(future)

# Sirf test period ke forecasts nikalain
prophet_forecast = prophet_forecast_full.tail(len(test_data))['yhat'].values

# Performance check karein
prophet_mae = mean_absolute_error(test_data['demand'], prophet_forecast)
prophet_rmse = np.sqrt(mean_squared_error(test_data['demand'], prophet_forecast))
prophet_mape = np.mean(np.abs((test_data['demand']-prophet_forecast)/test_data['demand'])) *100

print(f"Prophet MAE: {prophet_mae:.2f}")
print(f"Prophet RMSE: {prophet_rmse:.2f}")
print(f"Prophet MAPE: {prophet_mape:.2f}%")
print("=" * 50)

# ==================== MODEL COMPARISON ====================
print("MODEL COMPARISON")
print("=" * 50)
print(f"ARIMA MAE: {arima_mae:.2f}")
print(f"Prophet MAE: {prophet_mae:.2f}")
print("-" * 30)
print(f"ARIMA RMSE: {arima_rmse:.2f}")
print(f"Prophet RMSE: {prophet_rmse:.2f}")
print("-" * 30)
print(f"ARIMA MAPE: {arima_mape:.2f}%")
print(f"Prophet MAPE: {prophet_mape:.2f}%")
print("=" * 50)

# Kaunsa model behtar hai?
if arima_mae<prophet_mae:
    print("ARIMA model behtar perform kar raha hai!")
else:
    print("Prophet model behtar perform kar raha hai!")
    best_model = "Prophet"

print("="*50)

# ==================== PLOTS ====================
# ARIMA Plot
plt.figure(figsize=(10,10))

# Subplot 1: ARIMA
plt.subplot(2,1,1)
plt.plot(train_data.index, train_data['demand'], label='Training Data')
plt.plot(test_data.index, test_data['demand'],label="Actual Demand", color='green')
plt.plot(test_data.index, arima_forecast,label="ARIMA FORCAST", color='red',linestyle="--")
plt.fill_between(test_data.index, arima_conf_int[:,0],arima_conf_int[:, 1], color="pink", alpha=0.3, label="Confidence Interval")
plt.legend()
plt.title('SKU 123 - ARIMA Demand Forecasting')
plt.xlabel('Date')
plt.ylabel('Demand')
plt.xticks(rotation=45)

# Subplot 2: Prophet
plt.subplot(2, 1, 2)
plt.plot(train_data.index, train_data['demand'], label='Training Data')
plt.plot(test_data.index, test_data['demand'], label='Actual Demand', color='green')
plt.plot(test_data.index, prophet_forecast, label='Prophet Forecast', color='blue', linestyle='--')
plt.legend()
plt.title('SKU 123 - Prophet Demand Forecasting')
plt.xlabel('Date')
plt.ylabel('Demand')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# ==================== COMPARISON TABLE ====================
comparison_df = pd.DataFrame({
    'Date': test_data.index,
    'Actual': test_data['demand'].values,
    'Arima_Forcast': arima_forecast,
    'Arima_Error': test_data['demand'].values- arima_forecast,
    'Prophet_Forcast':prophet_forecast,
    'Prophet_Error': test_data['demand'].values - prophet_forecast,
})

print("COMPARISON TABLE (First 10 rows):")
print(comparison_df.head(10))
print("=" * 50)
print(f"Best performing model: {best_model}")