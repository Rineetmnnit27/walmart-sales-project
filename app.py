import streamlit as st
import pandas as pd
import joblib

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📈",
    layout="centered"
)

st.title("📈 Walmart Sales Forecasting")
st.write("Forecast sales for the next 12 weeks using the trained SARIMA model.")

# ==========================
# LOAD TRAINED MODEL
# ==========================

@st.cache_resource
def load_model():
    return joblib.load("sales_forecast_model.pkl")

model = load_model()

# ==========================
# GENERATE 12-WEEK FORECAST
# ==========================

forecast = model.get_forecast(steps=12)

future_sales = forecast.predicted_mean

forecast_df = pd.DataFrame({
    "Week": range(1, 13),
    "Forecasted Sales": future_sales.values
})

# ==========================
# USER INPUT
# ==========================

selected_week = st.selectbox(
    "Select Week",
    forecast_df["Week"]
)

# ==========================
# PREDICTION
# ==========================

predicted_sales = forecast_df.loc[
    forecast_df["Week"] == selected_week,
    "Forecasted Sales"
].iloc[0]

st.metric(
    label=f"Forecasted Sales for Week {selected_week}",
    value=f"${predicted_sales:,.2f}"
)

# ==========================
# SHOW FULL FORECAST TABLE
# ==========================

st.subheader("12-Week Forecast")

st.dataframe(
    forecast_df,
    use_container_width=True
)

# ==========================
# DOWNLOAD FORECAST
# ==========================

csv = forecast_df.to_csv(index=False)

st.download_button(
    label="📥 Download Forecast",
    data=csv,
    file_name="12_week_forecast.csv",
    mime="text/csv"
)