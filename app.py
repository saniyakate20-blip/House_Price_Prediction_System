import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
import joblib

df = pd.read_csv(r"D:\Machine Leraning\home price prediction\house_price_600_rows_sambhajinagar_mixed-4.csv")
# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df.duplicated().sum())

X = df.drop(columns="Price_lakh")
y = df["Price_lakh"]

X_train ,X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=42)
# print("training data size:",len(X_train))
# print("testing data  size:",len(X_test))

categorical_features = ["Location","Furnished"]
numerical_features = ["Area_sqft","Bedrooms","Bathrooms","Age_years","Parking"]

numerical_pipeline = Pipeline([("impute",SimpleImputer(strategy="median")),
                               ("scale",StandardScaler())])

categorical_pipeline = Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                                 ("encode", OneHotEncoder(handle_unknown="ignore"))])


preprocessor = ColumnTransformer([
    ("num",numerical_pipeline,numerical_features),
    ("cat",categorical_pipeline,categorical_features)
])
model_pipeline = Pipeline([
    ("prep",preprocessor),
    ("reg",LinearRegression())

])

model_pipeline.fit(X_train,y_train)
# accuracy_score = model.score(X_test,y_test)
# print("accuracy",accuracy_score)

joblib.dump(model_pipeline,"house_price_predictor.joblib")

import streamlit as st 
model = joblib.load("D:\Machine Leraning\home price prediction\house_price_predictor.joblib")
st.title("House Price Predictor")
st.subheader("welcome")
# Area_sqft,Bedrooms,Bathrooms,Age_years,Location,Parking,Furnished

Area_sqft = st.number_input("Enter Area :")
Bedrooms = st.number_input("Enter No. Of Bedrooms:")
Bathrooms = st.number_input("Enter no. of Bathrooms:")
Age_years = st.number_input("Enter no. of Age of House:")
Location = st.selectbox("Enter Location:",['Pune', 'Nagpur', 'Nashik', 'Thane', 'Mumbai','Chhatrapati Sambhajinagar'])
Parking = st.number_input("Enter no. of Parking",max_value=2,min_value=0,step=1)
Furnished = st.selectbox("Is House Furnished or not:",['Yes','No'])
if st.button("Predict"):
    input_data = pd.DataFrame([{
        "Area_sqft":Area_sqft,
        "Bedrooms":Bedrooms,
        "Bathrooms":Bathrooms,
        "Age_years":Age_years,
        "Location":Location,
        "Parking":Parking,
        "Furnished":Furnished
    }])
    prediction  = model.predict(input_data)[0]
    st.success(f"House Price is {prediction:.2f} lakhs")

