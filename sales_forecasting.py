import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_squared_error, mean_absolute_error

print("=== Step 1: Generating Sales Time Series ===")
date_range = pd.date_range(start='2023-01-01', end='2025-12-01', freq='MS')
n_months = len(date_range)
np.random.seed(42)
baseline_trend = np.linspace(10000, 25000, n_months)
seasonality = 4000 * np.sin(2 * np.pi * np.array(range(n_months)) / 12)
noise = np.random.normal(0, 1500, n_months)
df = pd.DataFrame({'Sales': baseline_trend + seasonality + noise}, index=date_range)

print("\n=== Step 2: Decomposing Time Series ===")
decomposition = seasonal_decompose(df['Sales'], model='additive')
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
decomposition.trend.plot(ax=ax1, title='Observed Trend Component')
decomposition.seasonal.plot(ax=ax2, title='Annual Seasonality Component')
decomposition.resid.plot(ax=ax3, title='Residual Noise')
plt.tight_layout()
plt.savefig('sales_decomposition.png')
plt.close()

print("\n=== Step 3: Splitting Historical Data ===")
train_df = df.iloc[:-6]
test_df = df.iloc[-6:]

print("\n=== Step 4: Generating Baseline Forecast ===")
history = list(train_df['Sales'].values)
predictions = []
for i in range(len(test_df)):
    pred_val = np.mean(history[-3:])
    predictions.append(pred_val)
    history.append(test_df['Sales'].iloc[i])

test_df = test_df.copy()
test_df['Forecast'] = predictions

print("\n=== Step 5: Visualizing Performance ===")
plt.figure(figsize=(10, 5))
plt.plot(train_df.index, train_df['Sales'], label='Historical Training Sales', color='blue')
plt.plot(test_df.index, test_df['Sales'], label='Actual Sales (Test Window)', color='green', marker='o')
plt.plot(test_df.index, test_df['Forecast'], label='Predicted Sales (Forecast)', color='red', linestyle='--', marker='x')
plt.title('E-Commerce Sales Forecasting Performance Analysis')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('sales_forecast_vs_actual.png')
plt.close()
print("Project 2 Complete. Images saved successfully.")