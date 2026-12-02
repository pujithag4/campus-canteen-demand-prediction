# Campus Canteen Demand Prediction

A beginner-friendly machine learning project that estimates daily demand for canteen food items using sample historical order data.

> **Academic/demo project:** The included dataset is synthetic sample data generated for learning. Predictions are not operational forecasts and should not be used for real inventory decisions without real, representative order records and further validation.

## Problem Statement

Canteens need to estimate how much of each food item students may order. This project demonstrates how a regression model can learn simple patterns from historical order counts and produce an estimated demand for an item and day of the week.

## Objectives

- Explore and prepare order data.
- Train a machine learning regression model.
- Evaluate predictions using MAE, RMSE, and R².
- Predict demand for a selected item and weekday.
- Visualize actual versus predicted values.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Repository Structure

```text
campus-canteen-demand-prediction/
├── data/
│   └── sample_orders.csv
├── models/                  # Trained model is saved here
├── results/                 # Evaluation plot is saved here
├── src/
│   ├── train_model.py
│   └── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/pujithag4/campus-canteen-demand-prediction.git
cd campus-canteen-demand-prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train and evaluate the model

```bash
python src/train_model.py
```

The script prints evaluation metrics and saves the trained model to `models/demand_model.joblib`. It also saves an actual-versus-predicted chart in `results/`.

### 5. Make a prediction

Run this after training:

```bash
python src/predict.py --item Dosa --day Monday
```

Example output format:

```text
Estimated Dosa orders for Monday: 54
```

Your result may differ if you change the dataset or model settings.

## Dataset

`data/sample_orders.csv` contains one row per item per day, with these columns:

| Column | Description |
|---|---|
| `date` | Date of the record |
| `item` | Canteen food item |
| `day_of_week` | Day name |
| `is_weekend` | 1 for Saturday/Sunday, otherwise 0 |
| `orders` | Number of orders (target) |

The sample dataset is generated and is not collected from a real college canteen.

## Model

A Scikit-learn pipeline combines one-hot encoding for item and weekday with a Random Forest Regressor. The data is split into training and testing sets.

Metrics:
- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of determination

## Future Improvements

- Replace sample data with anonymized real order history.
- Add price, weather, holidays, and academic calendar features.
- Compare multiple regression algorithms.
- Use chronological validation for time-based forecasting.
- Build a simple dashboard for canteen staff.

## Author

**Pujitha G.**  
B.Tech – Artificial Intelligence and Data Science  
Sri Manakula Vinayagar Engineering College  
GitHub: [@pujithag4](https://github.com/pujithag4)  
LinkedIn: [Pujitha G](https://www.linkedin.com/in/pujitha-g-07373b3a8/)

## License

This project is intended for educational use. Add a license if you decide how you want others to reuse the code.
