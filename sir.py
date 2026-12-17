
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Flat Rent Estimator",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Flat Rent Estimator")
st.subheader("AI Powered House Rent Prediction System")
st.write("Find estimated flat rent across Indian cities.")


# ---------------- LOAD DATASET ----------------

url = "https://raw.githubusercontent.com/mohamedsalama-eng/Indian-House-Rent/main/Indian_House_Rent_Dataset.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(url)

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # Convert numeric columns
    for col in ["Size", "Rent"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Extract BHK numbers
    df["BHK"] = pd.to_numeric(
        df["BHK"].astype(str).str.extract(r"(\d+\.?\d*)")[0],
        errors="coerce"
    )

    # Extract Bathroom numbers
    df["Bathroom"] = pd.to_numeric(
        df["Bathroom"].astype(str).str.extract(r"(\d+\.?\d*)")[0],
        errors="coerce"
    )

    # Clean city names
    cities = [
        "Kolkata",
        "Mumbai",
        "Bangalore",
        "Delhi",
        "Chennai",
        "Hyderabad"
    ]

    def clean_city(value):

        value = str(value).lower()

        for city in cities:
            if city.lower() in value:
                return city

        return np.nan

    df["City"] = df["City"].apply(clean_city)

    # Clean furnishing status
    def clean_furnishing(value):

        value = str(value).lower()

        if "semi" in value:
            return "Semi-Furnished"

        elif "unfurnished" in value:
            return "Unfurnished"

        elif "furnished" in value:
            return "Furnished"

        return np.nan

    df["Furnishing Status"] = df["Furnishing Status"].apply(
        clean_furnishing
    )

    # Remove missing values
    df = df.dropna(
        subset=[
            "City",
            "BHK",
            "Size",
            "Bathroom",
            "Furnishing Status",
            "Rent"
        ]
    )

    # Remove invalid values
    df = df[
        (df["Rent"] > 0) &
        (df["Size"] > 0) &
        (df["BHK"] > 0) &
        (df["Bathroom"] > 0)
    ]

    return df


try:
    df = load_data()

except Exception as e:
    st.error("Dataset loading error. Please check your dataset URL.")
    st.stop()


if len(df) < 10:
    st.error("Not enough clean data to train the model.")
    st.stop()


# ---------------- DATASET OVERVIEW ----------------

st.header("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Flats", len(df))

with col2:
    st.metric("Average Rent", "₹" + str(round(df["Rent"].mean())))

with col3:
    st.metric(
        "Average Size",
        str(round(df["Size"].mean())) + " Sq.ft"
    )

with col4:
    st.metric("Total Cities", df["City"].nunique())


# ---------------- FEATURES AND TARGET ----------------

x = df[
    [
        "City",
        "BHK",
        "Size",
        "Bathroom",
        "Furnishing Status"
    ]
]

y = df["Rent"]


# ---------------- TRAIN TEST SPLIT ----------------

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# ---------------- LINEAR REGRESSION ----------------

numeric_features = ["BHK", "Size", "Bathroom"]
categorical_features = ["City", "Furnishing Status"]

linear_preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

linear_model = Pipeline(
    steps=[
        ("preprocessor", linear_preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(x_train, y_train)

y_pred = linear_model.predict(x_test)


# ---------------- POLYNOMIAL REGRESSION ----------------

poly_numeric = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("poly", PolynomialFeatures(degree=2, include_bias=False))
    ]
)

poly_preprocessor = ColumnTransformer(
    transformers=[
        ("num", poly_numeric, numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

poly_model = Pipeline(
    steps=[
        ("preprocessor", poly_preprocessor),
        ("model", LinearRegression())
    ]
)

poly_model.fit(x_train, y_train)

y_pred_poly = poly_model.predict(x_test)


# ---------------- MODEL EVALUATION ----------------

st.header("📈 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Linear Regression")

    st.metric(
        "MAE",
        "₹" + str(round(mean_absolute_error(y_test, y_pred)))
    )

    st.metric(
        "RMSE",
        "₹" + str(round(np.sqrt(mean_squared_error(y_test, y_pred))))
    )

    st.metric(
        "R2 Score",
        round(r2_score(y_test, y_pred), 3)
    )

with col2:
    st.subheader("Polynomial Regression")

    st.metric(
        "MAE",
        "₹" + str(round(mean_absolute_error(y_test, y_pred_poly)))
    )

    st.metric(
        "RMSE",
        "₹" + str(round(np.sqrt(mean_squared_error(y_test, y_pred_poly))))
    )

    st.metric(
        "R2 Score",
        round(r2_score(y_test, y_pred_poly), 3)
    )


# ---------------- USER INPUT ----------------

st.header("🏡 Enter Flat Details")

col1, col2 = st.columns(2)

with col1:

    city = st.selectbox(
        "Select City",
        sorted(df["City"].unique())
    )

    bhk = st.number_input(
        "Enter BHK",
        min_value=1,
        max_value=10,
        value=2
    )

    size = st.number_input(
        "Enter Flat Size (Sq.ft)",
        min_value=100,
        max_value=10000,
        value=1000
    )

with col2:

    bathroom = st.number_input(
        "Enter Bathroom",
        min_value=1,
        max_value=10,
        value=2
    )

    furnishing = st.selectbox(
        "Furnishing Status",
        ["Unfurnished", "Semi-Furnished", "Furnished"]
    )

    model_choice = st.selectbox(
        "Select Prediction Model",
        ["Linear Regression", "Polynomial Regression"]
    )


# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Flat Rent", use_container_width=True):

    user_data = pd.DataFrame([{
        "City": city,
        "BHK": bhk,
        "Size": size,
        "Bathroom": bathroom,
        "Furnishing Status": furnishing
    }])

    if model_choice == "Linear Regression":

        prediction = linear_model.predict(user_data)[0]

    else:

        prediction = poly_model.predict(user_data)[0]

    prediction = max(0, prediction)

    st.success("Flat Rent Prediction Completed!")

    st.subheader("🏠 Estimated Monthly Rent")

    st.title("₹" + format(round(prediction), ","))


# ---------------- SCATTER PLOT ----------------

st.header("📊 Flat Size vs Rent Scatter Plot")

fig, ax = plt.subplots(figsize=(10, 5))

ax.scatter(
    df["Size"],
    df["Rent"],
    alpha=0.5
)

ax.set_xlabel("Flat Size (Sq.ft)")
ax.set_ylabel("Monthly Rent (₹)")
ax.set_title("Flat Size vs Monthly Rent")

ax.grid(True)

st.pyplot(fig)


# ---------------- ACTUAL VS PREDICTED ----------------

st.header("📈 Actual Rent vs Predicted Rent")

fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.scatter(
    y_test,
    y_pred,
    alpha=0.5,
    label="Linear Regression"
)

ax2.scatter(
    y_test,
    y_pred_poly,
    alpha=0.5,
    label="Polynomial Regression"
)

ax2.set_xlabel("Actual Rent (₹)")
ax2.set_ylabel("Predicted Rent (₹)")
ax2.set_title("Actual vs Predicted Rent")

ax2.legend()
ax2.grid(True)

st.pyplot(fig2)


# ---------------- DATASET TABLE ----------------

st.header("📋 Dataset Preview")

st.dataframe(df.head(20), use_container_width=True)

st.caption("Flat Rent Estimator | Built using Python, Pandas, Scikit-learn and Streamlit")
      
