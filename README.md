# ENERGYWISE AI

Smart Energy Consumption Prediction & Analysis, powered by the included `Energy_dataset.csv`.

## Run locally

This project has no package-install step or external runtime dependencies. With Node.js 18+ installed, open a terminal in this folder and run:

```powershell
npm start
```

Then open `http://localhost:5173`.

## What it does

- Loads and validates the real CSV at startup.
- Builds timestamp features, imputes numeric values, and one-hot encodes categories.
- Trains Linear Regression, Decision Tree Regression, and Random Forest Regression using a reproducible 80/20 split.
- Calculates MAE, RMSE, R², MAPE, feature importance, correlations, IQR anomalies, intensity, machine/shift/mode analysis, insights and predictions from the dataset.
- Excludes `energy_kWh` and `forecast_energy_kWh` from model inputs; the latter is shown only as a baseline on the trend chart.

If the CSV is missing, invalid, empty, or lacks `energy_kWh`, the app returns a clear startup error instead of silently using replacement data.
