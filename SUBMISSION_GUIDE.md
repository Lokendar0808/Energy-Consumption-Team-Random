# ENERGYWISE AI — Submission Guide

## Files to submit

- `Energy_dataset.csv` — the real source dataset.
- `ml_pipeline.py` — the complete Python/scikit-learn ML pipeline.
- `requirements.txt` — required Python libraries.
- `server.js` and `public/` — the interactive EnergyWise AI dashboard.
- `artifacts/energywise_best_model.joblib` — trained best model.
- `artifacts/model_comparison.csv` — calculated holdout metrics for every model.
- `artifacts/energy_anomalies.csv` — IQR anomaly results.
- `artifacts/pipeline_report.json` — dataset, model and pipeline summary.

## Run the Python ML pipeline

```powershell
pip install -r requirements.txt
python ml_pipeline.py
```

## Run the dashboard

```powershell
npm start
```

Then open `http://localhost:5173` and use **AI Pipeline** to explain the end-to-end workflow during the demonstration.

## Viva summary

The project predicts `energy_kWh` from actual electrical, operational, production and environmental conditions. It creates time features, imputes missing values, one-hot encodes categories, performs a reproducible 80/20 split, compares Linear Regression, Decision Tree Regression and Random Forest Regression, selects the best actual model using RMSE, detects IQR high-energy anomalies and saves the trained model for reuse.

`energy_kWh`, `forecast_energy_kWh`, `energy_state`, and `allocation_recommendation` are excluded from training inputs to prevent leakage.
