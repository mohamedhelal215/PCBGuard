from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("features_trainval.csv")

X, y = df.drop(columns=[c for c in ["label", "Image", "image_id"] if c in df.columns]).select_dtypes(include="number").fillna(0), df["label"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
print("Macro F1:", round(f1_score(y_te, m.predict(X_te), average="macro"), 4))

joblib.dump(m, "pcb_rf_model.joblib")