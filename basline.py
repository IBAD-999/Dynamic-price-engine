import pandas as pd #pandas humney isliya lagya hai takey hum data ko easily manipulate kar saken
import numpy as np #numpy humney isliya lagya hai takey hum numerical operations easily kar saken
import matplotlib.pyplot as plt #matplotlib humney isliya lagya hai takey hum data ko visualize kar saken
from xgboost import XGBRegressor #xgboost humney isliya lagya hai takey hum powerful machine learning models bana saken
from lightgbm import LGBMRegressor #lightgbm humney isliya lagya hai takey hum fast and efficient models bana saken
from sklearn.model_selection import train_test_split #sklearn humney isliya lagya hai takey hum apne data ko training aur testing sets mein divide kar saken
from sklearn.metrics import mean_absolute_error, mean_squared_error

#Data load karein 
df = pd.read_csv('sales_data.csv') #csv say data load kr rhey hn
df['date'] = pd.to_datetime(df['date'])

# SKU 123 ka data alag karein (Is waqt hum sirf ek product par focus kar rahe hain)
sku123 = df[df['sku_id']==123].copy()

# Feature Engineering - Time-based features banayein
# Yeh features model ko time patterns samajhne mein madad karenge
sku123['day_of_week'] = sku123['date'].dt.day_of_week #haftey ko din (0=Monday , 6=Sunday)
sku123['day_of_month'] = sku123['date'].dt.day # Mahine ka din
sku123['month'] = sku123['date'].dt.month # Mahina
sku123['week_of_year'] = sku123['date'].dt.isocalendar().week #saal ka week
sku123['year'] = sku123['date'].dt.year #year ka liya

# Lag features banayein (pichle dinon ki demand)
# Yeh model ko past trends samajhne mein madad karega
for lag in[1,7,14,30]: #lag feature is liya istemal kar rahy hn takey hum pichly kuch dinon ki demand ko samajh saken
    sku123[f'demand_lag_{lag}'] = sku123['demand'].shift(lag) #shift function say hum pichly din ki demand ko current row mein le aate hn

# Price change features - Price ka demand par effect dekhene ke liye
sku123['price_change'] = sku123['our_price'] - sku123['base_price'] #price change ka feature banaya hai takey hum dekh saken ke price change ka demand par kya effect hota hai
sku123['price_ratio'] = sku123['our_price'] / sku123['base_price'] #price ratio ka feature banaya hai takey hum dekh saken ke price ratio ka demand par kya effect hota hai

#Remove the Nan values which comes from lag features
# Jab hum shift karte hain toh pehle rows mein NaN aata hai
sku123 = sku123.dropna() #NaN values ko hata diya hai takey model train kar saken

# Features aur target variable alag karein
# Features: Wo cheezein jo hum model ko sikhayenge
# Target: Wo cheez jo hum predict karna chahte hain (demand)
features = ['day_of_week', 'day_of_month', 'month', 'week_of_year', 'year',
            'demand_lag_1', 'demand_lag_7', 'demand_lag_14', 'demand_lag_30',
            'price_change', 'price_ratio','our_price','base_price']

X = sku123[features] #features matrix
y = sku123['demand'] #target variable

# Data ko train aur test mein baantein (last 30 days test ke liye)
X_train = X.iloc[:-30] #training data
X_test = X.iloc[-30:] #testing data
y_train = y.iloc[:-30] #training target
y_test = y.iloc[-30:] #testing target

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# ==================== XGBOOST MODEL ====================
print("XGBOOST MODEL TRAINING...")
print("-" * 40)

# XGBoost model ka setup 
xgb_model = XGBRegressor(
    n_estimators=100, #trees ki tadaad
    learning_rate=0.1, #learning rate
    max_depth=6, #tree ki maximum depth
    subsample=0.8, #data ko kitna sample karna hai har tree ke liye
    random_state=42 #random state for reproducibility
)

# Model ko train karein
xgb_model.fit(X_train, y_train)

#Test data par predictions karein
xgb_forecast = xgb_model.predict(X_test)

#Model ki performace measure karein
xgb_mae = mean_absolute_error(y_test, xgb_forecast) #Average kitna error hy
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_forecast)) #Bade error ko zyada weight deta hai
xgb_mape = np.mean(np.abs((y_test - xgb_forecast)/y_test)) * 100 #Percentage error mape ka kam ya hy humay model ki accuracy ka pata chal jata hy

# ==================== LIGHTGBM MODEL ====================
print("\nLIGHTGBM MODEL TRAINING...")
print("-" * 40)

# LightGBM model ka setup karein
lgbm_model = LGBMRegressor(
    n_estimators=100, #trees ki tadaad
    Learning_rate=0.1, #learning rate
    max_depth=6, #tree ki maximum depth
    subsample=0.8, #data ko kitna sample karna hai har tree ke liye
    random_state=42 #random state for reproducibility
)

# Model ko train karein
lgbm_model.fit(X_train, y_train)

# Test data par predictions banayein
lgbm_forcast = lgbm_model.predict(X_test)

# Model ki performance check karein
lgbm_mae = mean_absolute_error(y_test, lgbm_forcast) #Average kitna error hy
lgbm_rmse = np.sqrt(mean_squared_error(y_test, lgbm_forcast)) #Bade error ko zyada weight deta hai
lgbm_mape = np.mean(np.abs((y_test - lgbm_forcast)/y_test)) *100 #Percentage error mape ka kam ya hy humay model ki accuracy ka pata chal jata hy

print(f"LightGBM MAE: {lgbm_mae:.2f}")
print(f"LightGBM RMSE: {lgbm_rmse:.2f}")
print(f"LightGBM MAPE: {lgbm_mape:.2f}%")

# ==================== BASELINE MODELS SE COMPARE ====================
# (Yeh woh values hain jo aapne ARIMA aur Prophet se nikali thin)
# Agar nahi hain toh manually daal dein

# Example values (aap apne actual values se replace karein)
arima_mae = 245.32 #ARIMA model ka MAE
prophet_mae = 228.76  # Apna Prophet MAE yahan daalein

print("\n" + "="*60)
print("Model comparison with Baseline Models")
print("="*60)
print(f"ARIMA MAE:     {arima_mae:.2f}")
print(f"Prophet MAE:   {prophet_mae:.2f}")
print(f"XGBoost MAE:   {xgb_mae:.2f}")
print(f"LightGBM MAE:  {lgbm_mae:.2f}")
print("-"*60)

# Check kaunsa model best hai
model = {
    'ARIMA': arima_mae,
    'Prophet': prophet_mae,
    'XGBoost': xgb_mae,
    'LightGBM': lgbm_mae
}

best_model = min(model, key=model.get) #jis model ka mae sabse kam hoga wo best hoga
print(f"Best Model is: {best_model}(Lowest MAE: {model[best_model]:.2f})")

# Feature Importance dekhein - Konsi features zyada important hai
print("\nFEATURE IMPORTANCE (XGBoost):")
features_importance = pd.DataFrame({
    'feature': features,
    'importance': xgb_model.feature_importances_
})

features_importance = features_importance.sort_values('importance', ascending=False)
print(features_importance)

# ==================== PLOTS ====================
plt.figure(figsize=(15, 10))

# Actual vs Forecast plot
plt.subplot(2, 1, 1)
plt.plot(sku123['date'].iloc[-60:-30], y_train.tail(30), label='Last 30 Training Days', alpha=0.7)
plt.plot(sku123['date'].iloc[-30:], y_test.values, label='Actual Demand', color='green', linewidth=2)
plt.plot(sku123['date'].iloc[-30:], xgb_forecast, label='XGBoost Forecast', color='red', linestyle='--')
plt.plot(sku123['date'].iloc[-30:], lgbm_forcast, label='LightGBM Forecast', color='blue', linestyle='--')
plt.legend()
plt.title('SKU 123 - XGBoost vs LightGBM Demand Forecasting')
plt.xlabel('Date')
plt.ylabel('Demand')
plt.xticks(rotation=45)

# Error comparison plot
plt.subplot(2, 1, 2)
models = ['ARIMA', 'Prophet', 'XGBoost', 'LightGBM']
mae_values = [arima_mae, prophet_mae, xgb_mae, lgbm_mae]

plt.bar(models, mae_values, color=['orange', 'cyan', 'red', 'blue'])
plt.title('Model Comparison - MAE Values')
plt.xlabel('Models')
plt.ylabel('MAE (Lower is Better)')
plt.grid(axis='y', alpha=0.3)

for i,v in enumerate(mae_values): #for loop say har bar ke upar value show karwa rhey hn
    plt.text(i, v + 5, f'{v:.2f}', ha='center', fontweight='bold') #bar ke upar value show karne ke liye
plt.tight_layout()
plt.show()

# ==================== PREDICTION TABLE ====================
results_df = pd.DataFrame({
    'Date': sku123['date'].iloc[-30:].values,
    'Actual': y_test.values,
    'XGBoost_Forecast': xgb_forecast,
    'XGBoost_Error': y_test.values - xgb_forecast,
    'LightGBM_Forecast': lgbm_forcast,
    'LightGBM_Error': y_test.values - lgbm_forcast
})

print("\nPREDICTION RESULTS (First 10 rows):")
print(results_df.head(10))

# Final advice
print("\n" + "="*60)
print("ADVICE FOR PRODUCTION:")
print("="*60)
if best_model in ['XGBoost', 'LightGBM']:
    print(" Machine Learning models baseline se behtar hain!")
    print(" Production mein inmein se best model use karein")
else:
    print(" Baseline models abhi behtar hain")
    print("Feature engineering improve karein ya zyada data collect karein")
print("="*60)
