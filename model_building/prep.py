
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
DATA = Path("data/SuperKart.csv")
OUT = Path("artifacts"); OUT.mkdir(exist_ok=True)
TARGET = "Product_Store_Sales_Total"
df = pd.read_csv(DATA)
df = df.drop_duplicates().copy()
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].astype(str).str.strip().replace({"reg":"Regular","REG":"Regular"})
df["Product_Category_Prefix"] = df["Product_Id"].astype(str).str.extract(r"^([A-Za-z]{2})", expand=False).fillna("Unknown")
df = df.drop(columns=["Product_Id"])
X, y = df.drop(columns=[TARGET]), df[TARGET].astype(float)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
for name, value in {"X_train":X_train,"X_test":X_test,"y_train":y_train,"y_test":y_test}.items():
    value.to_csv(OUT / f"{name}.csv", index=False)
print("Prepared train/test data:", X_train.shape, X_test.shape)
