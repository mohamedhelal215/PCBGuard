import joblib
import pandas as pd

model = joblib.load("pcb_rf_model.joblib")
df = pd.read_csv("features_test.csv")

cols_to_drop = [c for c in ["label", "image_id","image"] if c in df.columns]
X = df.drop(columns=cols_to_drop).fillna(0)
preds = model.predict(X)

print("Classes:", getattr(model, "classes_", "N/A"))
print("Features:", getattr(model, "feature_names_in_", "N/A"))
print("Sample predictions:", preds[:5])