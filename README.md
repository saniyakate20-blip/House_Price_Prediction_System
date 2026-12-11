# 🏠  House Price Predictor

An end-to-end Machine Learning web application that predicts residential property prices (in ₹ Lakhs) across six cities in Maharashtra using **Scikit-Learn** and **Streamlit**.

---

## 📌 Overview

This application takes key property attributes—such as square footage, room counts, property age, city location, parking availability, and furnishing status—and predicts the estimated market price in real time. 

By wrapping preprocessing and modeling into a single Scikit-Learn `Pipeline`, the application ensures consistent data transformations during both model training and live inference.

---

## ✨ Features

- **Automated Preprocessing Pipeline:** Handles missing numerical values (median imputation + standard scaling) and categorical variables (most-frequent imputation + one-hot encoding).
- **Multi-City Support:** Trained on data covering **Mumbai, Pune, Thane, Nashik, Nagpur, and Chhatrapati Sambhajinagar**.
- **Interactive Web UI:** Clean, user-friendly interface built with **Streamlit** for instant price estimation.
- **Model Serialization:** Uses `joblib` to save and load the trained pipeline (`house_price_predictor.joblib`) without retraining.

---

## 📊 Dataset Details

The model is trained on a dataset of **600 residential records** (`Dataset.csv`) with the following schema:

| Feature | Type | Description | Values / Range |
| :--- | :--- | :--- | :--- |
| `Area_sqft` | Numerical | Total area of the house in square feet | ~450 – 3,000 sq. ft. |
| `Bedrooms` | Numerical | Number of bedrooms | 1 – 5 |
| `Bathrooms` | Numerical | Number of bathrooms | 1 – 4 |
| `Age_years` | Numerical | Age of the property in years | 0 – 30 years |
| `Location` | Categorical | City where the property is located | Mumbai, Pune, Thane, Nashik, Nagpur, Chhatrapati Sambhajinagar |
| `Parking` | Numerical | Number of available parking spaces | 0, 1, or 2 |
| `Furnished` | Categorical | Whether the property is furnished | `Yes`, `No` |
| **`Price_lakh`** | **Target** | **Property price in ₹ Lakhs** | **~15.0 – 231.0 Lakhs** |

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Data Manipulation:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LinearRegression`)
- **Model Persistence:** `joblib`
- **Frontend Web App:** `streamlit`

---

## 📂 Project Structure

```text
home-price-prediction/
│
├── Dataset.csv                                      # Training dataset
├── app.py                                           # Script to preprocess data, train model, and export .joblib and Streamlit web application for inference
├── house_price_predictor.joblib                     # Serialized Scikit-Learn pipeline
└── README.md                                        # Project documentation
