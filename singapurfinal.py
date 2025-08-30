# =====================================================
# Imports
# =====================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import time
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

# =====================================================
# Page Config (FIRST Streamlit command)
# =====================================================
icon = Image.open(r"C:/Users/admin/Desktop/work/Project/Singapur Sales/Singapur.jpg")
st.set_page_config(
    page_title="Singapore Housing Flat Resale Price Predictor",
    layout="wide",
    page_icon=icon
)

# =====================================================
# Load Data
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/admin/Desktop/work/Project/Singapur Sales/1990_2025_ResaleFlatPrices.csv")

    # Extract year & month
    df['resale_years'] = pd.to_datetime(df['month']).dt.year
    df['resale_months'] = pd.to_datetime(df['month']).dt.month

    # Split storey range
    df[['start_storey_range', 'end_storey_range']] = df['storey_range'].str.split(' TO ', expand=True)
    df['start_storey_range'] = df['start_storey_range'].astype(int)
    df['end_storey_range'] = df['end_storey_range'].astype(int)

    # Lease years/months
    df['remaining_lease_years'] = df['remaining_lease'].str.extract(r'(\d+)').astype(float)
    df['remaining_lease_months'] = df['remaining_lease'].str.extract(r'(\d+)\s*months').fillna(0).astype(float)

    # Final dataset
    df = df[['resale_years','resale_months','town','flat_type','street_name',
             'floor_area_sqm','flat_model','lease_commence_date',
             'start_storey_range','end_storey_range',
             'remaining_lease_years','remaining_lease_months',
             'resale_price']]
    return df

df = load_data()

# =====================================================
# Load Models
# =====================================================
xgb_model_path = r"C:/Users/admin/Desktop/work/Project/Singapur Sales/XGBRegressor.pkl"
with open(xgb_model_path, 'rb') as file:
    xgb_model = pickle.load(file)

scaler_path = r"C:/Users/admin/Desktop/work/Project/Singapur Sales/scaling_sing.pkl"
with open(scaler_path, "rb") as file_1:
    scaler_flat = pickle.load(file_1)

# =====================================================
# Header
# =====================================================
st.markdown(
    "<h1 style='text-align: center; color: gold;'>SINGAPORE RESALE FLAT PRICE PREDICTOR</h1>",
    unsafe_allow_html=True
)
st.write('***Welcome to the Singapore Resale Flat Price Prediction app.***')

# =====================================================
# Sidebar Navigation
# =====================================================
menu = st.sidebar.radio("Menu", ["Home", "Analyze", "Model", "Dashboard"])

# =====================================================
# HOME
# =====================================================
# =====================================================
# HOME
# =====================================================
if menu == "Home":
    st.title("🏠 Project Overview")

    st.markdown(
        """
        ## 📌 Project Title  
        **Singapore Resale Flat Prices Predicting**

        ---
        ### 🎯 Skills Takeaway From This Project
        - Data Wrangling  
        - Exploratory Data Analysis (EDA)  
        - Model Building  
        - Model Deployment  

        ---
        ### 🌍 Domain  
        **Real Estate**

        ---
        ### 📝 Problem Statement  
        The objective of this project is to develop a machine learning model and deploy it as a user-friendly web application that predicts the resale prices of flats in Singapore.  
        This predictive model will be based on historical data of resale flat transactions, and it aims to assist both potential buyers and sellers in estimating the resale value of a flat.

        ---
        ### 💡 Motivation  
        The resale flat market in Singapore is highly competitive, and it can be challenging to accurately estimate the resale value of a flat.  
        There are many factors that can affect resale prices, such as location, flat type, floor area, and lease duration.  
        A predictive model can help overcome these challenges by providing users with an estimated resale price based on these factors.

        ---
        ### 📍 Scope of the Project  
        - **Data Collection & Preprocessing**: Collect resale flat transaction data from HDB (1990 to Present) and clean it.  
        - **Feature Engineering**: Extract key features like town, flat type, storey range, floor area, flat model, and lease commence date.  
        - **Model Selection & Training**: Train ML regression models (Linear Regression, Decision Trees, Random Forests, XGBoost).  
        - **Model Evaluation**: Evaluate performance using MAE, MSE, RMSE, and R² Score.  
        - **Streamlit Web App**: Build an app to take user inputs and predict resale price.  
        - **Deployment**: Deploy on Render / Cloud for public use.  
        - **Testing & Validation**: Ensure accurate and reliable predictions.  

        ---
        ### 📦 Deliverables  
        - A trained machine learning model for resale price prediction.  
        - A user-friendly **Streamlit web application** (deployed on Render/Cloud).  
        - Documentation & usage instructions.  
        - Project report summarizing data analysis, model development, and deployment process.  

        ---
        👨‍💻 **Author: Raghuveer Hosamani R**  
        - MSc Data Science 
        - Data Science Enthusiast|| GUVI
        """
    )

# =====================================================
# ANALYZE
# =====================================================
elif menu == "Analyze":
    st.title("📊 Data Analysis - Distribution & Boxplots")

    fig, axes = plt.subplots(9, 2, figsize=(20, 35))

    sns.boxplot(data=df['resale_years'], ax=axes[0,0], color="green")
    sns.histplot(x=df['resale_years'], ax=axes[0,1], color="purple", kde=True)

    sns.boxplot(data=df['resale_months'], ax=axes[1,0], color="green")
    sns.histplot(x=df['resale_months'], ax=axes[1,1], color="purple", kde=True)

    sns.boxplot(data=df['floor_area_sqm'], ax=axes[2,0], color="green")
    sns.kdeplot(x=df['floor_area_sqm'], ax=axes[2,1], color="purple")

    sns.boxplot(data=df['lease_commence_date'], ax=axes[3,0], color="green")
    sns.histplot(x=df['lease_commence_date'], ax=axes[3,1], color="purple", kde=True)

    sns.boxplot(data=df['start_storey_range'], ax=axes[4,0], color="green")
    sns.histplot(x=df['start_storey_range'], ax=axes[4,1], color="purple", kde=True)

    sns.boxplot(data=df['end_storey_range'], ax=axes[5,0], color="green")
    sns.histplot(x=df['end_storey_range'], ax=axes[5,1], color="purple", kde=True)

    sns.boxplot(data=df['remaining_lease_years'], ax=axes[6,0], color="green")
    sns.histplot(x=df['remaining_lease_years'], ax=axes[6,1], color="purple", kde=True)

    sns.boxplot(data=df['remaining_lease_months'], ax=axes[7,0], color="green")
    sns.histplot(x=df['remaining_lease_months'], ax=axes[7,1], color="purple", kde=True)

    sns.boxplot(data=df['resale_price'], ax=axes[8,0], color="green")
    sns.kdeplot(x=df['resale_price'], ax=axes[8,1], color="purple")

    plt.tight_layout()
    st.pyplot(fig)

# =====================================================
# MODEL & PREDICTION
# =====================================================
elif menu == "Model":
    st.title("🤖 Model - Predict Flat Resale Price")

    # TODO: put your mapping functions here (town_mapping, flat_type_mapping, etc.)
    # For now, just placeholders:
    def town_mapping(x): return 0
    def flat_type_mapping(x): return 0
    def street_name_mapping(x): return 0
    def flat_model_mapping(x): return 0

    years = st.selectbox("Year", [str(i) for i in range(1990, 2025)])
    months = st.selectbox("Month", [str(i) for i in range(1, 13)])
    town = st.selectbox("Town", df['town'].unique())
    flat_type = st.selectbox("Flat Type", df['flat_type'].unique())
    street_name = st.selectbox("Street Name", df['street_name'].unique())
    flr_area_sqm = st.number_input("Floor Area (sqm)", min_value=31, max_value=280, step=1)
    flat_model = st.selectbox("Flat Model", df['flat_model'].unique())
    stry_start = st.number_input("Storey Start", min_value=1, max_value=50)
    stry_end = st.number_input("Storey End", min_value=1, max_value=50)
    re_les_year = st.number_input("Remaining Lease (years)", min_value=1, max_value=99)
    re_les_month = st.selectbox("Remaining Lease (months)", [str(i) for i in range(0, 12)])
    les_coms_dt = st.selectbox("Lease Commencement Date", [str(i) for i in range(1966, 2023)])

    if st.button("Predict"):
        try:
            input_data = np.array([
                int(years), int(months), town_mapping(town), flat_type_mapping(flat_type),
                street_name_mapping(street_name), int(flr_area_sqm), flat_model_mapping(flat_model),
                int(les_coms_dt), int(stry_start), int(stry_end),
                int(re_les_year), int(re_les_month)
            ]).reshape(1, -1)

            scaled = scaler_flat.transform(input_data)
            prediction = xgb_model.predict(scaled)
            st.success(f"Predicted resale price: ${prediction[0]:,.2f}")

        except Exception as e:
            st.error(f"Error in prediction: {e}")

# =====================================================
# DASHBOARD
# =====================================================
elif menu == "Dashboard":
    st.title("📊 Dashboard - Singapore Resale Flats")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📈 Total Transactions", len(df))
    with col2:
        st.metric("💰 Avg Price", f"${df['resale_price'].mean():,.0f}")
    with col3:
        st.metric("🏠 Max Price", f"${df['resale_price'].max():,.0f}")

    st.subheader("Price Trend by Year")
    price_trend = df.groupby("resale_years")['resale_price'].mean()
    st.line_chart(price_trend)

    st.subheader("Flat Type Distribution")
    flat_counts = df['flat_type'].value_counts()
    st.bar_chart(flat_counts)


