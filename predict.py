from pathlib import Path
import argparse
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "demand_model.joblib"

parser = argparse.ArgumentParser(description="Predict canteen item demand.")
parser.add_argument("--item", required=True, help="Example: Dosa")
parser.add_argument("--day", required=True,
                    choices=["Monday", "Tuesday", "Wednesday", "Thursday",
                             "Friday", "Saturday", "Sunday"])
args = parser.parse_args()

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run: python src/train_model.py")

model = joblib.load(MODEL_PATH)
row = pd.DataFrame([{
    "item": args.item,
    "day_of_week": args.day,
    "is_weekend": int(args.day in ["Saturday", "Sunday"]),
}])
estimate = max(0, round(float(model.predict(row)[0])))
print(f"Estimated {args.item} orders for {args.day}: {estimate}")
