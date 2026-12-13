import streamlit as st, pandas as pd, joblib

model = joblib.load("model/model.pkl")
locations = joblib.load("model/locations.pkl")
furnishing_options = joblib.load("model/furnishing.pkl")

st.title("House Price Predictor")
area = st.number_input("Carpet area (sq ft)", 100, 5000, 600)
bhk = st.number_input("BHK", 1, 10, 2)
bath = st.number_input("Bathrooms", 1, 10, 2)
balcony = st.number_input("Balconies", 0, 6, 1)
location = st.selectbox("Location", locations)
furnishing = st.selectbox("Furnishing", furnishing_options)

if st.button("Predict"):
    X = pd.DataFrame([[area, bhk, bath, balcony, location, furnishing]],
                     columns=["carpet_area","bhk","bathroom","balcony","location","furnishing"])
    price = model.predict(X)[0]
    st.success(f"Estimated price: Rs {price/1e5:,.1f} Lakh  (about Rs {price/1e7:.2f} Crore)")