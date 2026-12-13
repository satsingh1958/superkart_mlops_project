
import pandas as pd
from pathlib import Path
DATA = Path("data/SuperKart.csv")
EXPECTED = ["Product_Id","Product_Weight","Product_Sugar_Content","Product_Allocated_Area",
"Product_Type","Product_MRP","Store_Id","Store_Establishment_Year","Store_Size",
"Store_Location_City_Type","Store_Type","Product_Store_Sales_Total"]
df = pd.read_csv(DATA)
missing = sorted(set(EXPECTED) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")
print(f"Dataset registered: rows={len(df)}, columns={len(df.columns)}")
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print(df["Product_Store_Sales_Total"].describe())
