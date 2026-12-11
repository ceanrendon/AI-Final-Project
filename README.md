# The Linear Algebra Behind AI — Household Electricity Bill Regression

A linear algebra–focused regression project that builds and evaluates an Ordinary Least Squares (OLS) model to predict monthly household electricity bills in the Philippines (`monthly_bill_php`). The notebook walks step-by-step through the linear algebra foundations behind data representation, preprocessing, eigendecomposition, dimensionality reduction, and closed-form linear regression.

## Project Structure

```text
.
├── Regression.ipynb                     # Main analysis & regression notebook (Parts A–H)
├── data/
│   └── ph_household_electricity_bill.csv # Dataset (150 household samples, 5 features + target)
└── requirements.txt                     # Python dependencies
```

## Dataset

The dataset in `data/ph_household_electricity_bill.csv` contains **150 samples** (`n = 150`) and **5 input features** (`p = 5`):

| Feature | Description |
| :--- | :--- |
| `household_size` | Number of people in the household |
| `appliance_count` | Total number of appliances |
| `aircon_hours_per_day` | Daily air-conditioning usage (hours) |
| `floor_area_sqm` | Floor area of the home (m²) |
| `avg_temperature_celsius` | Average ambient temperature (°C) |

- **Target variable:** `monthly_bill_php` (continuous monthly electricity bill in Philippine Pesos).

## Notebook Walkthrough

`Regression.ipynb` is organized into eight parts:

- **Part A — Problem & Dataset Selection:** Loads the CSV dataset, defines the feature matrix $X_{\text{raw}} \in \mathbb{R}^{150 \times 5}$ and target vector $y \in \mathbb{R}^{150 \times 1}$, and inspects summary statistics.
- **Part B — Matrices:** Splits the data into 80% training (`120` samples) and 20% test (`30` samples) sets (`random_state=42`) and computes the Gram matrix $X^\top X$.
- **Part C — Vector Spaces:** Computes the matrix rank of $X_{\text{train}}$ (`rank = 5`), confirming full column rank.
- **Part D — Linear Transformations:** Represents z-score standardization as an affine/linear map $T(x) = M(x - \mu)$ with $M = \operatorname{diag}(1 / \sigma)$ fitted on the training set.
- **Part E — Matrix Properties (Determinant & Condition Number):** Evaluates $\det(X_{\text{std}}^\top X_{\text{std}}) \approx 1.0001 \times 10^{10}$ and condition number $\kappa \approx 6.07$ to assess numerical stability.
- **Part F — Eigenvalues & Eigenvectors:** Performs eigendecomposition (`np.linalg.eigh`) on the standardized training covariance matrix $C$, verifies $Cv = \lambda v$ (error $\approx 1.02 \times 10^{-15}$), and computes variance explained per component (largest eigenvalue explains `42.93%`).
- **Part G — Diagonalization:** Verifies $C = V \Lambda V^\top$ (reconstruction error $\approx 1.75 \times 10^{-15}$), checks the number of components needed for $\ge 95\%$ variance (`5`), and projects the standardized data onto the eigenbasis.
- **Part H — Building & Evaluating the Regression Model:** Fits closed-form OLS (`np.linalg.lstsq` with an added bias column) on both the standardized features and the PCA-projected features, compares RMSE and $R^2$, and plots a scree plot, 2D PCA projection scatter plot, and predicted-vs-actual comparison.

## Results Summary

On the 20% test split (`30` samples):

| Model Variant | RMSE (PHP) | $R^2$ Score |
| :--- | :---: | :---: |
| Full Standardized Features | `723.95` | `0.7726` |
| Reduced Eigenbasis / PCA ($k = 5$) | `723.95` | `0.7726` |

## Getting Started

1. **Create and activate a virtual environment** (optional if you already have `.venv` set up):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   Open `Regression.ipynb` in VS Code or Jupyter and run all cells using the `.venv` Python kernel.
