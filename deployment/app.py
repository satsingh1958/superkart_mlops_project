
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="SuperKart Sales Prediction", page_icon="🛒", layout="centered")
st.title("🛒 SuperKart Product-Store Sales Prediction")
st.write("Estimate sales for a product-store combination using product and store attributes.")
MODEL_PATH = Path(__file__).parent / "superkart_sales_model.joblib"
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
model = load_model()

with st.form("sales_inputs"):
    c1,c2 = st.columns(2)
    with c1:
        product_weight = st.number_input("Product weight", min_value=0.1, max_value=50.0, value=12.0)
        sugar = st.selectbox("Sugar content", ["Low Sugar","Regular","No Sugar"])
        allocated_area = st.number_input("Product allocated area", min_value=0.001, max_value=1.0, value=0.10)
        product_type = st.selectbox("Product type", ["Fruits and Vegetables","Snack Foods","Frozen Foods","Dairy","Household","Baking Goods","Canned","Health and Hygiene","Meat","Soft Drinks","Breads","Hard Drinks","Others","Starchy Foods","Breakfast","Seafood"])
        mrp = st.number_input("Product MRP", min_value=1.0, max_value=1000.0, value=150.0)
        product_prefix = st.selectbox("Product ID prefix", ["FD","NC","DR"])
    with c2:
        store_id = st.selectbox("Store", ["OUT001","OUT002","OUT003","OUT004"])
        establishment_year = st.selectbox("Store establishment year", [1987,1998,1999,2009])
        store_size = st.selectbox("Store size", ["Small","Medium","High"])
        city_tier = st.selectbox("Store city tier", ["Tier 1","Tier 2","Tier 3"])
        store_type = st.selectbox("Store type", ["Departmental Store","Supermarket Type1","Supermarket Type2","Food Mart"])
    submitted = st.form_submit_button("Predict sales")
if submitted:
    row = pd.DataFrame([{
        "Product_Weight":product_weight, "Product_Sugar_Content":sugar,
        "Product_Allocated_Area":allocated_area, "Product_Type":product_type,
        "Product_MRP":mrp, "Store_Id":store_id,
        "Store_Establishment_Year":establishment_year, "Store_Size":store_size,
        "Store_Location_City_Type":city_tier, "Store_Type":store_type,
        "Product_Category_Prefix":product_prefix
    }])
    prediction = float(model.predict(row)[0])
    st.success(f"Estimated product-store sales: {prediction:,.2f}")
    st.caption("This is a product-store sales estimate, not a weekly/monthly time-series forecast.")
