# Task 9: End-to-End Data Science Project (House Price Predictor)

**Author:** Inshirah Ansari
**Internship:** Synent Technologies, Data Science Internship Program

## Problem Statement

Build a complete data science project, from raw data to a deployed application, that predicts house prices from user input.


## Key Insights

- The final Random Forest model explains about 79% of the variation in house prices (R2 around 0.79).
- Carpet area and location are the main drivers of price, based on the exploratory charts.
- Packaging the model with Joblib and a Streamlit interface turns the analysis into a tool anyone can use without coding.

## Dataset

- **Name:** House Price Prediction dataset (residential listings from the Mumbai region, India)
- **Source:** Kaggle
- **File:** `data/Housing.csv`
- **Target variable:** `price` (converted from "Lac"/"Cr" text into rupees)

## Workflow

1. **Data collection:** downloaded the dataset from Kaggle.
2. **Data cleaning:** converted price text into numbers, extracted carpet area and BHK, handled missing values and removed extreme outliers.
3. **Exploratory data analysis:** plotted the price distribution, price vs carpet area, and median price by location.
4. **Model building:** trained a Random Forest Regressor inside a scikit-learn pipeline (one-hot encoding for location and furnishing) on six features: carpet area, BHK, bathrooms, balconies, location and furnishing.
5. **Deployment:** saved the model with Joblib and built a **Streamlit** app that predicts the price from user input.

## Results

- Model: Random Forest Regressor
- R2 score on test data: 0.787 (the model explains about 79% of the variation in house prices)
- Key insight: location and carpet area are the main drivers of price.
- The app takes user input and returns an estimated price instantly.


## Screenshots

- app dashboard
- House price predictor
- BHK, Balconies, Bathroom,Location,Furnishing then Predict
- Price vs Carpet area
- Price Distribution
- Median

## App Features

- User input: carpet area, BHK, bathrooms, balconies, location, furnishing
- Prediction output: estimated price in Lakh and Crore rupees
- Simple, clean user interface

## How to Run

1. Clone the repository and open its folder.
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Start the app:
   ```
   streamlit run app.py
   ```

## Project Structure

```
├── data/Housing.csv
├── notebooks/09_end_to_end.ipynb
├── model/model.pkl
├── app.py
├── requirements.txt
└── README.md
```

## Tools Used

Python, Pandas, Scikit-learn, Joblib, Streamlit, Google Colab
