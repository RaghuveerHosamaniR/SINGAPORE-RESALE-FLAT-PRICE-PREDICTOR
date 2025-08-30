# SINGAPORE-RESALE-FLAT-PRICE-PREDICTOR
The project aims to build a machine learning model and deploy it as a user-friendly web app to predict resale prices of flats in Singapore. Using historical transaction data, the model helps buyers and sellers estimate flat values, enabling informed decisions in the property market.


**🏠 Singapore Resale Flat Price Prediction
📌 Project Overview**

This project develops a machine learning model to predict the resale prices of flats in Singapore.
The model is trained on historical resale flat transactions and deployed as a Streamlit web application.
The app provides insights through EDA (Exploratory Data Analysis) and enables users to predict flat prices based on flat details.

🎯 **Objective**

To assist potential buyers and sellers in estimating flat resale values, helping them make more informed property decisions.

📂 **Dataset**

The dataset contains resale flat prices from 1990 to 2025, with features such as:

month → Transaction date

town → Town location of the flat

flat_type → Type of flat (3-room, 4-room, etc.)

storey_range → Floor range of the flat

floor_area_sqm → Size of the flat in sqm

flat_model → Model type of the flat

lease_commence_date → Lease year

resale_price → Target variable (price in SGD)

**⚙️ Technologies Used**

Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost)

Streamlit (for deployment)

EDA tools (Visualization & Insights)

📊 Features of the Web App

✅ Upload dataset
✅ Perform EDA (Analyze button for insights & visualizations)
✅ Train multiple models (Linear Regression, Random Forest, XGBoost, Decision Tree)
✅ Compare performance (MSE, MAE, R² Score)
✅ Predict resale price based on user input


3️⃣ Run Streamlit App
streamlit run app.py

📈 Model Training

Preprocessing: Label Encoding, Standardization, Feature Engineering (splitting storey_range & month)

**Models used:**

Linear Regression

Decision Tree Regressor

Random Forest Regressor

XGBoost Regressor

Best model selected based on R² score and error metrics

👨‍💻 Author

Raghuveer Hosamani R
MSc Data Science | Data Science Enthusiast
