# Household Electricity Bill Predictor

A machine learning project that predicts monthly household electricity bills in the Philippines (`monthly_bill_php`) using linear regression, while breaking down the core linear algebra concepts behind the model.

## Project Files

- `Regression.ipynb` — Step-by-step notebook covering data loading, preprocessing, linear algebra analysis, model training, and visualizations.
- `data/ph_household_electricity_bill.csv` — Dataset with 150 household records.
- `requirements.txt` — Required Python packages.

## Dataset

Each of the **150 samples** includes **5 inputs** used to predict the **monthly electricity bill (PHP)**:

- `household_size` — Number of people in the home
- `appliance_count` — Total number of appliances
- `aircon_hours_per_day` — Daily air-conditioning usage (hours)
- `floor_area_sqm` — Floor area (m²)
- `avg_temperature_celsius` — Average temperature (°C)

## What the Notebook Does

1. **Data & Matrices** — Loads the dataset, splits it into 80% training (`120` rows) and 20% testing (`30` rows), and checks matrix properties (rank, determinant, condition number).
2. **Standardization** — Scales all features to have zero mean and unit variance so they are on the same scale.
3. **PCA & Eigenvectors** — Finds the main directions of variation in the data and checks how many components are needed to capture 95% of the variance.
4. **Regression & Evaluation** — Trains Ordinary Least Squares (OLS) regression models on both the standardized features and PCA-reduced features, then plots predictions against actual bills.

## Results

Evaluated on the 30-sample test set:

| Model | RMSE (PHP) | R² Score |
| :--- | :---: | :---: |
| Full Standardized Features | 723.95 | 0.7726 |
| PCA Features (5 components) | 723.95 | 0.7726 |

## How to Run

1. Install the dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Open `Regression.ipynb` in VS Code or Jupyter and run all cells.
