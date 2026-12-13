import pandas as pd, numpy as np, joblib, sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

df = pd.read_csv("data/Housing.csv", engine="python", on_bad_lines="skip").drop_duplicates()

def to_rupees(x):
    try:
        num, unit = str(x).split()
        num = float(num.replace(",", ""))
        unit = unit.lower()
        return num*1e7 if unit == "cr" else num*1e5 if unit == "lac" else np.nan
    except Exception:
        return np.nan

df["price"] = df["Amount(in rupees)"].apply(to_rupees)
df["carpet_area"] = pd.to_numeric(df["Carpet Area"].astype(str).str.replace(",", "").str.extract(r"([\d.]+)")[0], errors="coerce")
df["bhk"] = pd.to_numeric(df["Title"].str.extract(r"(\d+)\s*BHK")[0], errors="coerce")
df["bathroom"] = pd.to_numeric(df["Bathroom"], errors="coerce")
df["balcony"] = pd.to_numeric(df["Balcony"], errors="coerce")
df["furnishing"] = df["Furnishing"].fillna("Unknown")

df = df[["price","carpet_area","bhk","bathroom","balcony","location","furnishing"]]
df = df.dropna(subset=["price","carpet_area","bhk"])
df["bathroom"] = df["bathroom"].fillna(df["bathroom"].median())
df["balcony"] = df["balcony"].fillna(0)
lo, hi = df["price"].quantile([0.01, 0.99])
df = df[(df["price"] >= lo) & (df["price"] <= hi)]

features = ["carpet_area","bhk","bathroom","balcony","location","furnishing"]
Xtr, Xte, ytr, yte = train_test_split(df[features], df["price"], test_size=0.2, random_state=42)
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["location","furnishing"])], remainder="passthrough")
model = Pipeline([("prep", pre),
                  ("model", RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=3, random_state=42, n_jobs=-1))]).fit(Xtr, ytr)

print("R2:", r2_score(yte, model.predict(Xte)))
print("sklearn version:", sklearn.__version__)

joblib.dump(model, "model/model.pkl", compress=3)
joblib.dump(sorted(df["location"].unique().tolist()), "model/locations.pkl")
joblib.dump(sorted(df["furnishing"].unique().tolist()), "model/furnishing.pkl")
print("Saved model files in model/")