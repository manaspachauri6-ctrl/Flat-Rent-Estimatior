
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score


# PAGE SETTINGS
st.set_page_config(
    page_title="Flat Rent Estimator",
    page_icon="🏠",
    layout="wide"
)


# CUSTOM DESIGN
st.markdown("""
<style>

.stApp {
    background-color: #f1f5f9;
}

.main-title {
    background: linear-gradient(120deg,#4338ca,#be185d);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
}

div.stButton > button {
    background: linear-gradient(90deg,#4338ca,#be185d);
    color: white;
    border-radius: 12px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# TITLE
st.markdown("""
<div class="main-title">
<h1>🏠 Flat Rent Estimator</h1>
<h4>AI Powered House Rent Prediction System</h4>
<p>Find estimated flat rent across Indian cities</p>
</div>
""", unsafe_allow_html=True)


# DATASET
url = "https://raw.githubusercontent.com/mohamedsalama-eng/Indian-House-Rent/main/Indian_House_Rent_Dataset.csv"

df = pd.read_csv(url)


# DATASET OVERVIEW
st.subheader("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Flats", len(df))

with col2:
    st.metric("Average Rent", "₹" + str(round(df["Rent"].mean())))

with col3:
    st.metric("Average Size", str(round(df["Size"].mean())) + " Sq.ft")


with st.expander("View Dataset"):
    st.dataframe(df.head(10), use_container_width=True)


# DATA CLEANING
df = df.dropna()
df = df.drop_duplicates()


# FEATURES AND TARGET
x = df[[
    "City",
    "BHK",
    "Size",
    "Bathroom",
    "Furnishing Status"
]]

y = df["Rent"]


# ONE HOT ENCODING
x = pd.get_dummies(
    x,
    columns=["City", "Furnishing Status"]
)


# TRAIN TEST SPLIT
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)


# LINEAR REGRESSION
model = LinearRegression()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)


# LINEAR EVALUATION
mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# POLYNOMIAL REGRESSION
poly = PolynomialFeatures(degree=2)

x_train_poly = poly.fit_transform(x_train)

x_test_poly = poly.transform(x_test)

poly_model = LinearRegression()

poly_model.fit(x_train_poly, y_train)

y_pred_poly = poly_model.predict(x_test_poly)


# POLYNOMIAL EVALUATION
mse_poly = mean_squared_error(y_test, y_pred_poly)

rmse_poly = np.sqrt(mse_poly)

r2_poly = r2_score(y_test, y_pred_poly)


# VISUALIZATION
st.divider()

st.header("📈 Data Visualization")

tab1, tab2, tab3 = st.tabs([
    "Rent Distribution",
    "Scatter Plot",
    "City Analysis"
])


# HISTOGRAM
with tab1:

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="Rent",
        bins=30,
        kde=True,
        color="#6366f1",
        ax=ax
    )

    ax.set_title("Distribution of Flat Rent")

    st.pyplot(fig)

    plt.close(fig)


# COLOURFUL SCATTER PLOT
with tab2:

    st.subheader("🏠 Flat Size vs Rent Analysis")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=df,
        x="Size",
        y="Rent",
        hue="BHK",
        size="Bathroom",
        palette="viridis",
        sizes=(40, 200),
        alpha=0.7,
        ax=ax
    )

    ax.set_title(
        "Flat Size vs Monthly Rent",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Flat Size (Sq.ft)")

    ax.set_ylabel("Monthly Rent (₹)")

    ax.grid(True, linestyle="--", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)


# CITY ANALYSIS
with tab3:

    fig, ax = plt.subplots(figsize=(10, 5))

    city_rent = df.groupby("City")["Rent"].mean().sort_values(
        ascending=False
    )

    city_rent.plot(
        kind="bar",
        color=sns.color_palette("husl", len(city_rent)),
        ax=ax
    )

    ax.set_title("Average Rent by City")

    ax.set_ylabel("Average Rent (₹)")

    plt.xticks(rotation=45)

    st.pyplot(fig)

    plt.close(fig)


# MODEL PERFORMANCE
st.divider()

st.header("🤖 Machine Learning Model Performance")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Linear Regression")

    st.metric("MSE", round(mse, 2))

    st.metric("RMSE", round(rmse, 2))

    st.metric("R2 Score", round(r2, 3))


with col2:

    st.subheader("Polynomial Regression")

    st.metric("MSE", round(mse_poly, 2))

    st.metric("RMSE", round(rmse_poly, 2))

    st.metric("R2 Score", round(r2_poly, 3))


# MODEL COMPARISON
st.subheader("📊 Model Comparison")

comparison = pd.DataFrame({
    "Model": ["Linear", "Polynomial"],
    "RMSE": [rmse, rmse_poly]
})

fig, ax = plt.subplots(figsize=(8, 4))

sns.barplot(
    data=comparison,
    x="Model",
    y="RMSE",
    hue="Model",
    palette="magma",
    legend=False,
    ax=ax
)

ax.set_title("RMSE Comparison")

st.pyplot(fig)

plt.close(fig)


# USER INPUT
st.divider()

st.markdown("""
<h2 style="color:#4338ca;">
🏡 Enter Your Flat Details
</h2>
""", unsafe_allow_html=True)


col1, col2 = st.columns(2)

with col1:

    city = st.selectbox(
        "🌆 Select City",
        sorted(df["City"].unique())
    )

    bhk = st.selectbox(
        "🛏️ Select BHK",
        sorted(df["BHK"].unique())
    )

    size = st.number_input(
        "📐 Enter Flat Size (Sq.ft)",
        min_value=100,
        max_value=10000,
        value=1000
    )


with col2:

    bathroom = st.selectbox(
        "🚿 Select Bathroom",
        sorted(df["Bathroom"].unique())
    )

    furnishing = st.selectbox(
        "🛋️ Furnishing Status",
        sorted(df["Furnishing Status"].unique())
    )


# PREDICTION BUTTON
if st.button("🔍 Predict Flat Rent"):

    flat = pd.DataFrame([{
        "City": city,
        "BHK": bhk,
        "Size": size,
        "Bathroom": bathroom,
        "Furnishing Status": furnishing
    }])

    flat = pd.get_dummies(
        flat,
        columns=["City", "Furnishing Status"]
    )

    flat = flat.reindex(
        columns=x_train.columns,
        fill_value=0
    )

    # LINEAR PREDICTION
    result = model.predict(flat)

    # POLYNOMIAL PREDICTION
    poly_flat = poly.transform(flat)

    result_poly = poly_model.predict(poly_flat)

    st.success("Prediction Completed Successfully!")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Linear Regression Rent",
            "₹" + format(max(0, result[0]), ",.0f")
        )

    with col2:

        st.metric(
            "Polynomial Regression Rent",
            "₹" + format(max(0, result_poly[0]), ",.0f")
        )

    st.info("These are estimated monthly rents, not guaranteed market prices.")


# FOOTER
st.divider()

st.markdown("""
<center>
<h4>🏠 Flat Rent Estimator</h4>
<p>Built using Python | Streamlit | Machine Learning</p>
</center>
""", unsafe_allow_html=True)
