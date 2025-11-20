import os
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta

# Optional imports for advanced features
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

# ----------------- Streamlit Page Config ----------------- #
st.set_page_config(
    page_title="Smart City Climate and Pollution Insights",
    page_icon="SC",
    layout="wide"
)

# ----------------- File Paths ----------------- #
CLIMATE_PATH = "data/city_daily_climate.csv"
AQI_PATH = "data/city_daily_aqi.csv"


# ----------------- Data Generation (if no CSV) ----------------- #
def generate_sample_data():
    """
    If the user does not have real CSVs, this function creates
    synthetic demo data for 3 cities for one year.
    """
    cities = ["Mumbai", "Delhi", "Pune"]
    start_date = datetime.today() - timedelta(days=365)
    dates = pd.date_range(start_date, periods=365)

    climate_rows = []
    aqi_rows = []

    rng = np.random.default_rng(42)

    for city in cities:
        # Base parameters per city
        if city == "Mumbai":
            base_temp = 28
            base_aqi = 160
        elif city == "Delhi":
            base_temp = 25
            base_aqi = 220
        else:  # Pune
            base_temp = 24
            base_aqi = 140

        for d in dates:
            # Simple season effect
            month = d.month
            if 6 <= month <= 9:  # monsoon
                temp = base_temp - rng.normal(1.5, 1.0)
                rainfall = max(0, rng.normal(15, 10))
                aqi = base_aqi - rainfall * 0.7 + rng.normal(0, 15)
            elif 3 <= month <= 5:  # summer
                temp = base_temp + rng.normal(3, 1.5)
                rainfall = max(0, rng.normal(1, 2))
                aqi = base_aqi + rng.normal(20, 20)
            else:  # winter / others
                temp = base_temp - rng.normal(2, 1.0)
                rainfall = max(0, rng.normal(2, 3))
                aqi = base_aqi + rng.normal(10, 15)

            humidity = np.clip(rng.normal(70, 10), 40, 95)
            min_temp = temp - rng.normal(3, 0.8)
            max_temp = temp + rng.normal(3, 0.8)

            # climate row
            climate_rows.append(
                {
                    "date": d.date().isoformat(),
                    "city": city,
                    "avg_temp_c": round(temp, 1),
                    "min_temp_c": round(min_temp, 1),
                    "max_temp_c": round(max_temp, 1),
                    "rainfall_mm": round(rainfall, 1),
                    "humidity_pct": int(humidity),
                }
            )

            # pollution row
            pm25 = max(10, aqi * 0.5 + rng.normal(0, 10))
            pm10 = max(20, aqi * 0.8 + rng.normal(0, 15))
            no2 = max(5, aqi * 0.1 + rng.normal(0, 3))
            so2 = max(2, aqi * 0.05 + rng.normal(0, 1))
            co = max(0.1, aqi * 0.002 + rng.normal(0, 0.1))

            aqi_rows.append(
                {
                    "date": d.date().isoformat(),
                    "city": city,
                    "aqi": int(np.clip(aqi, 20, 400)),
                    "pm25": int(pm25),
                    "pm10": int(pm10),
                    "no2": round(no2, 1),
                    "so2": round(so2, 2),
                    "co": round(co, 2),
                }
            )

    climate_df = pd.DataFrame(climate_rows)
    aqi_df = pd.DataFrame(aqi_rows)

    os.makedirs("data", exist_ok=True)
    climate_df.to_csv(CLIMATE_PATH, index=False)
    aqi_df.to_csv(AQI_PATH, index=False)

    return climate_df, aqi_df


# ----------------- Data Loader ----------------- #
@st.cache_data
def load_data():
    if os.path.exists(CLIMATE_PATH) and os.path.exists(AQI_PATH):
        climate_df = pd.read_csv(CLIMATE_PATH)
        aqi_df = pd.read_csv(AQI_PATH)
    else:
        st.warning(
            "Real CSV files not found. Generating synthetic demo data for 3 cities."
        )
        climate_df, aqi_df = generate_sample_data()

    climate_df["date"] = pd.to_datetime(climate_df["date"])
    aqi_df["date"] = pd.to_datetime(aqi_df["date"])
    df = pd.merge(climate_df, aqi_df, on=["date", "city"], how="inner")

    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Summer",
            4: "Summer",
            5: "Summer",
            6: "Monsoon",
            7: "Monsoon",
            8: "Monsoon",
            9: "Monsoon",
            10: "Post-monsoon",
            11: "Post-monsoon",
        }
    )

    df = df.sort_values(["city", "date"])
    df["aqi_7d_avg"] = df.groupby("city")["aqi"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["temp_7d_avg"] = df.groupby("city")["avg_temp_c"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    return df


# ----------------- Helper Functions ----------------- #
def classify_aqi(aqi_value: float):
    if aqi_value <= 50:
        return "Good"
    elif aqi_value <= 100:
        return "Moderate"
    elif aqi_value <= 200:
        return "Unhealthy (Sensitive)"
    elif aqi_value <= 300:
        return "Unhealthy"
    else:
        return "Very Unhealthy or Hazardous"


def get_health_message(aqi_value: float):
    category = classify_aqi(aqi_value)
    if category == "Good":
        return "Air quality is good. Outdoor activities are safe."
    elif category == "Moderate":
        return "Air quality is acceptable. Some pollutants may be a concern for a very small number of people."
    elif category == "Unhealthy (Sensitive)":
        return "People with respiratory issues should reduce prolonged outdoor exertion."
    elif category == "Unhealthy":
        return "Everyone may begin to experience health effects. Limit outdoor activities."
    else:
        return "Serious health effects possible. Avoid outdoor exposure as much as possible."


def simple_trend_forecast(city_df, days_ahead=7):
    """
    Simple fallback forecasting method based on linear trend
    over the last 60 days.
    """
    city_df = city_df.sort_values("date")
    last_60 = city_df.tail(60).copy()
    if len(last_60) < 10:
        last_aqi = last_60["aqi"].iloc[-1]
        future_dates = [city_df["date"].max() + timedelta(days=i) for i in range(1, days_ahead + 1)]
        return pd.DataFrame(
            {"date": future_dates, "predicted_aqi": [last_aqi] * days_ahead}
        )

    last_60 = last_60.reset_index(drop=True)
    last_60["t"] = np.arange(len(last_60))

    X = last_60[["t"]].values
    y = last_60["aqi"].values

    t_mean = X.mean()
    y_mean = y.mean()
    num = ((X.flatten() - t_mean) * (y - y_mean)).sum()
    den = ((X.flatten() - t_mean) ** 2).sum()
    if den == 0:
        slope = 0.0
    else:
        slope = num / den
    intercept = y_mean - slope * t_mean

    last_t = last_60["t"].iloc[-1]
    future_rows = []
    for i in range(1, days_ahead + 1):
        t_future = last_t + i
        pred = intercept + slope * t_future
        pred = float(np.clip(pred, 20, 500))
        date_future = city_df["date"].max() + timedelta(days=i)
        future_rows.append({"date": date_future, "predicted_aqi": int(pred)})

    return pd.DataFrame(future_rows)


def prophet_aqi_forecast(city_df, days_ahead=7):
    """
    Forecast AQI using Prophet if available.
    """
    if not PROPHET_AVAILABLE:
        return None

    city_df = city_df.sort_values("date")
    df_prophet = city_df[["date", "aqi"]].rename(columns={"date": "ds", "aqi": "y"})
    if len(df_prophet) < 20:
        return None

    model = Prophet(daily_seasonality=True, yearly_seasonality=True)
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=days_ahead)
    forecast = model.predict(future)

    future_forecast = forecast.tail(days_ahead)[["ds", "yhat"]].copy()
    future_forecast.rename(columns={"ds": "date", "yhat": "predicted_aqi"}, inplace=True)
    future_forecast["predicted_aqi"] = future_forecast["predicted_aqi"].clip(20, 500).astype(int)
    return future_forecast


def get_city_aggregates(df):
    """
    Aggregate metrics per city for clustering and comparison.
    """
    agg = (
        df.groupby("city")
        .agg(
            avg_aqi=("aqi", "mean"),
            avg_pm25=("pm25", "mean"),
            avg_pm10=("pm10", "mean"),
            avg_temp=("avg_temp_c", "mean"),
            avg_rainfall=("rainfall_mm", "mean"),
        )
        .reset_index()
    )
    return agg


def label_clusters_by_aqi(agg_df_with_cluster):
    """
    Map numeric clusters to human readable labels based on
    average AQI per cluster.
    """
    cluster_means = (
        agg_df_with_cluster.groupby("cluster")["avg_aqi"].mean().sort_values()
    )
    labels = {}
    cluster_ids_sorted = list(cluster_means.index)

    if len(cluster_ids_sorted) == 1:
        labels[cluster_ids_sorted[0]] = "Mixed pollution level"
    elif len(cluster_ids_sorted) == 2:
        labels[cluster_ids_sorted[0]] = "Lower pollution cluster"
        labels[cluster_ids_sorted[1]] = "Higher pollution cluster"
    else:
        labels[cluster_ids_sorted[0]] = "Lower pollution cluster"
        labels[cluster_ids_sorted[1]] = "Medium pollution cluster"
        labels[cluster_ids_sorted[2]] = "Higher pollution cluster"

    return labels


# ----------------- UI Sections ----------------- #
def overview_section(df, city):
    st.subheader(f"City Overview: {city}")
    city_df = df[df["city"] == city].copy()
    city_df = city_df.sort_values("date")

    last_date = city_df["date"].max().date()
    last_30 = city_df[city_df["date"] >= (city_df["date"].max() - timedelta(days=30))]

    curr_aqi = last_30["aqi"].iloc[-1]
    curr_temp = last_30["avg_temp_c"].iloc[-1]
    avg_aqi_30 = last_30["aqi"].mean()
    avg_temp_30 = last_30["avg_temp_c"].mean()
    avg_rain_30 = last_30["rainfall_mm"].mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current AQI", f"{int(curr_aqi)}", help=f"As of {last_date}")
    with col2:
        st.metric("Last 30 days Avg AQI", f"{avg_aqi_30:.1f}")
    with col3:
        st.metric("Current Temperature (°C)", f"{curr_temp:.1f}")
    with col4:
        st.metric("30-day Avg Rainfall (mm)", f"{avg_rain_30:.1f}")

    st.caption(f"Air Quality Category: {classify_aqi(curr_aqi)}")
    st.info(get_health_message(curr_aqi))


def trends_section(df, city):
    st.subheader("Climate and Pollution Trends")
    city_df = df[df["city"] == city].copy()
    city_df = city_df.sort_values("date")

    colA, colB = st.columns(2)
    with colA:
        st.markdown("AQI Trend (Daily and 7-day Average)")
        aqi_plot_df = city_df[["date", "aqi", "aqi_7d_avg"]].set_index("date")
        st.line_chart(aqi_plot_df)

    with colB:
        st.markdown("Temperature and Rainfall Trend")
        temp_plot_df = city_df[["date", "avg_temp_c", "rainfall_mm"]].set_index("date")
        st.line_chart(temp_plot_df)


def analysis_section(df, city):
    st.subheader("Correlation and High Pollution Days")
    city_df = df[df["city"] == city].copy()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("Correlation between Climate and AQI")
        corr_cols = ["aqi", "avg_temp_c", "rainfall_mm", "humidity_pct", "pm25", "pm10"]
        corr_df = city_df[corr_cols].corr().round(2)
        st.dataframe(corr_df)

        st.caption(
            "A negative value in 'AQI vs Rainfall' suggests that higher rainfall is associated with lower AQI."
        )

    with col2:
        st.markdown("Rainfall vs AQI (Scatter Plot)")
        st.scatter_chart(
            city_df,
            x="rainfall_mm",
            y="aqi",
        )

    st.markdown("Top 10 Most Polluted Days")
    top_polluted = city_df.sort_values("aqi", ascending=False).head(10)
    top_polluted_display = top_polluted[["date", "aqi", "pm25", "pm10", "avg_temp_c", "rainfall_mm"]]
    top_polluted_display["date"] = top_polluted_display["date"].dt.date
    st.table(top_polluted_display)


def forecast_section(df, city):
    st.subheader("AQI Forecast and Recommendations")
    city_df = df[df["city"] == city].copy()
    city_df = city_df.sort_values("date")

    forecast_df = None
    method_used = ""

    if PROPHET_AVAILABLE:
        forecast_df = prophet_aqi_forecast(city_df, days_ahead=7)
        method_used = "Prophet-based forecast"
    if forecast_df is None:
        forecast_df = simple_trend_forecast(city_df, days_ahead=7)
        if method_used == "":
            method_used = "Simple linear trend forecast (fallback)"

    forecast_df["AQI Category"] = forecast_df["predicted_aqi"].apply(classify_aqi)

    st.markdown(f"Next 7 Days AQI Forecast ({method_used})")
    display_df = forecast_df.copy()
    display_df["date"] = display_df["date"].dt.date
    st.table(display_df)

    avg_forecast = forecast_df["predicted_aqi"].mean()
    worst_day = forecast_df.loc[forecast_df["predicted_aqi"].idxmax()]

    st.markdown("Summary")
    st.write(
        f"- Average predicted AQI over next 7 days: {avg_forecast:.1f} "
        f"({classify_aqi(avg_forecast)})"
    )
    st.write(
        f"- Highest predicted AQI: {worst_day['predicted_aqi']} on {worst_day['date'].date()} "
        f"({classify_aqi(worst_day['predicted_aqi'])})"
    )

    st.markdown("General Health Recommendations (Based on Forecast)")
    if avg_forecast <= 100:
        st.success(
            "Overall air quality is expected to remain acceptable. Normal outdoor activities are fine, "
            "but sensitive individuals should still be cautious on moderate AQI days."
        )
    elif avg_forecast <= 200:
        st.warning(
            "Some days may fall into the unhealthy range for sensitive groups. "
            "People with asthma, children, and the elderly should limit prolonged outdoor activities during afternoon hours."
        )
    else:
        st.error(
            "Air quality is expected to be generally unhealthy. Limit outdoor exposure, especially during peak traffic hours. "
            "Masks (N95) and indoor air purification are recommended if possible."
        )


def comparison_section(df):
    st.subheader("City Comparison")
    cities = sorted(df["city"].unique())
    if len(cities) < 2:
        st.info("Need at least two cities for comparison.")
        return

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        city1 = st.selectbox("Select first city", cities, key="city1")
    with col_sel2:
        remaining = [c for c in cities if c != city1]
        city2 = st.selectbox("Select second city", remaining, key="city2")

    city_df1 = df[df["city"] == city1].copy()
    city_df2 = df[df["city"] == city2].copy()

    last_90_start1 = city_df1["date"].max() - timedelta(days=90)
    last_90_start2 = city_df2["date"].max() - timedelta(days=90)

    last_90_1 = city_df1[city_df1["date"] >= last_90_start1]
    last_90_2 = city_df2[city_df2["date"] >= last_90_start2]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"Summary for {city1} (last 90 days)")
        st.metric("Average AQI", f"{last_90_1['aqi'].mean():.1f}")
        st.metric("Average Temperature (°C)", f"{last_90_1['avg_temp_c'].mean():.1f}")
        st.metric("Average Rainfall (mm)", f"{last_90_1['rainfall_mm'].mean():.1f}")
    with col2:
        st.markdown(f"Summary for {city2} (last 90 days)")
        st.metric("Average AQI", f"{last_90_2['aqi'].mean():.1f}")
        st.metric("Average Temperature (°C)", f"{last_90_2['avg_temp_c'].mean():.1f}")
        st.metric("Average Rainfall (mm)", f"{last_90_2['rainfall_mm'].mean():.1f}")

    st.markdown("AQI Comparison Over Time (last 90 days)")
    comp_df = pd.concat(
        [
            last_90_1[["date", "aqi"]].assign(city=city1),
            last_90_2[["date", "aqi"]].assign(city=city2),
        ]
    )
    comp_pivot = comp_df.pivot(index="date", columns="city", values="aqi")
    st.line_chart(comp_pivot)

    st.markdown("Temperature Comparison Over Time (last 90 days)")
    comp_temp_df = pd.concat(
        [
            last_90_1[["date", "avg_temp_c"]].assign(city=city1),
            last_90_2[["date", "avg_temp_c"]].assign(city=city2),
        ]
    )
    comp_temp_pivot = comp_temp_df.pivot(index="date", columns="city", values="avg_temp_c")
    st.line_chart(comp_temp_pivot)


def clustering_section(df):
    st.subheader("City Clustering and Profiles")

    if not SKLEARN_AVAILABLE:
        st.warning("scikit-learn is not installed. Clustering feature is disabled.")
        st.info("Install it with: pip install scikit-learn")
        return

    agg = get_city_aggregates(df)
    if agg.shape[0] < 2:
        st.info("Need at least two cities for clustering.")
        return

    features = ["avg_aqi", "avg_pm25", "avg_pm10", "avg_temp", "avg_rainfall"]
    X = agg[features].values

    # Standardize features
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    X_scaled = (X - means) / stds

    n_clusters = min(3, agg.shape[0])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    agg["cluster"] = kmeans.fit_predict(X_scaled)

    labels = label_clusters_by_aqi(agg)
    agg["cluster_label"] = agg["cluster"].map(labels)

    st.markdown("Cluster Summary (per city)")
    st.dataframe(agg[["city", "avg_aqi", "avg_pm25", "avg_pm10", "avg_temp", "avg_rainfall", "cluster_label"]])

    st.markdown("Average metrics per cluster")
    cluster_summary = (
        agg.groupby("cluster_label")[["avg_aqi", "avg_pm25", "avg_pm10", "avg_temp", "avg_rainfall"]]
        .mean()
        .round(1)
    )
    st.table(cluster_summary)


def raw_data_section(df, city):
    st.subheader("Raw Data Preview")
    city_df = df[df["city"] == city].copy()
    city_df_display = city_df.sort_values("date", ascending=False).head(100)
    city_df_display["date"] = city_df_display["date"].dt.date
    st.dataframe(city_df_display)


# ----------------- Main App ----------------- #
def main():
    st.title("Smart City Climate and Pollution Insights Platform")
    st.write(
        "This dashboard analyzes climate (temperature, rainfall) and air quality (AQI, PM2.5, PM10) "
        "data for multiple cities and provides trends, correlations, comparison, clustering, and forecast."
    )

    df = load_data()
    cities = sorted(df["city"].unique())

    with st.sidebar:
        st.header("Controls")
        default_city = cities[0] if len(cities) > 0 else None
        city = st.selectbox("Select City", cities, index=0 if default_city else None)
        section = st.radio(
            "Select View",
            [
                "Overview",
                "Trends",
                "Analysis",
                "Forecast and Recommendations",
                "City Comparison",
                "Clustering",
                "Raw Data",
            ],
        )
        st.markdown("---")
        st.caption("The dataset is for demonstration. You can replace the CSVs with real city data.")

    if section == "Overview":
        overview_section(df, city)
    elif section == "Trends":
        trends_section(df, city)
    elif section == "Analysis":
        analysis_section(df, city)
    elif section == "Forecast and Recommendations":
        forecast_section(df, city)
    elif section == "City Comparison":
        comparison_section(df)
    elif section == "Clustering":
        clustering_section(df)
    else:
        raw_data_section(df, city)


if __name__ == "__main__":
    main()