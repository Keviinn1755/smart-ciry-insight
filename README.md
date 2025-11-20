# Smart City Climate and Pollution Insights Platform

This project is an interactive analytics dashboard that analyzes **climate** (temperature, rainfall, humidity) and **air quality** (AQI, PM2.5, PM10, gases) data for multiple cities.  
It provides insights, trends, comparisons, clustering, and forecasting to help understand environmental conditions in cities.

---

## 1. Features

### 1.1 City Overview
- Current AQI and temperature  
- 30-day averages  
- Health-based AQI category  
- Short health advisory  

### 1.2 Trend Analysis
- AQI trends (daily + 7-day rolling average)  
- Temperature and rainfall trend graphs  
- Seasonal patterns  

### 1.3 Correlation & Pollution Insights
- Correlation table: AQI, rainfall, temperature, PM2.5, PM10  
- Scatter plot: Rainfall vs AQI  
- Top polluted days  

### 1.4 City Comparison
Compare two cities based on:
- AQI  
- Temperature  
- Rainfall  
- Time-series comparison charts  

### 1.5 Clustering (K-Means)
Cities grouped into:
- High pollution cluster  
- Medium pollution cluster  
- Low pollution cluster  

### 1.6 Forecasting (Prophet or Trend Model)
Predicts next 7 days AQI using:
- Facebook Prophet (if installed)  
- Linear trend model (fallback)

### 1.7 Raw Data Viewer
See latest city-wise data entries.

---

## 2. Tech Stack

- Python  
- Streamlit  
- Pandas, NumPy  
- scikit-learn (K-Means Clustering)  
- Prophet (Time-series Forecasting)  
- Git & GitHub  

---

## 3. Project Tree

```
smart-city-insight/
│
├─ app.py
└─ data/
├─ city_daily_climate.csv
└─ city_daily_aqi.csv

If data files are missing, synthetic data is auto-generated.
``` 

## 4. How It Works (High-Level)

### 4.1 Data Loading / Generation
- Loads CSV datasets from the `data/` folder for:
  - Temperature  
  - Humidity  
  - Rainfall  
  - AQI  
  - PM2.5 / PM10 / NO₂ / SO₂ / CO  
- If these CSVs are missing, the system automatically generates **synthetic climate and AQI data for the last 1 year** for 3 cities (Mumbai, Delhi, Pune).

---

### 4.2 Preprocessing
- Merge climate and AQI datasets into a unified DataFrame.
- Convert and clean date fields.
- Extract additional features:
  - Month  
  - Year  
  - Season (Winter, Summer, Monsoon, Post-Monsoon)
- Compute rolling averages:
  - 7-day AQI moving average  
  - 7-day temperature moving average  

---

### 4.3 Analytics & Visualization
- Time-series trend analysis for AQI and temperature.
- Correlation analysis among environmental variables.
- Scatter analysis (e.g., Rainfall vs AQI).
- Seasonal pattern evaluations.
- City-wise comparisons (AQI, Temperature, Rainfall).
- Top 10 polluted days for each city.

---

### 4.4 Machine Learning
#### A. K-Means Clustering  
Used to cluster cities based on:
- Average AQI  
- PM2.5 / PM10  
- Average temperature  
- Average rainfall

Clusters classify cities into:
- Low pollution cluster  
- Medium pollution cluster  
- High pollution cluster  

#### B. Forecasting
- Uses **Facebook Prophet** for advanced forecasting (if installed)
- Falls back to a **Linear Trend Forecast model**  
- Predicts AQI values for the next **7 days**

---

### 4.5 Dashboard UI (Streamlit)
The dashboard is completely interactive and built using Streamlit.

Left sidebar includes:
1. **Overview**
2. **Trends**
3. **Analysis**
4. **Forecast**
5. **Comparison**
6. **Clustering**
7. **Raw Data**

Each page displays visual charts, tables, metrics, and insights.

---

## 5. Future Improvements
- Integration with live Weather & AQI APIs for real-time data.
- Ward-level or area-level pollution mapping.
- Deep learning-based AQI prediction models.
- GIS-based pollution hotspot visualization.
- Mobile-friendly UI or React-based front-end.

---

## 6. Use Cases
- Smart city planning & decision support.
- Environmental & pollution monitoring.
- Government and policy data analysis.
- Academic data science & ML projects.
- Demonstrating end-to-end workflow:
  
  **Data → Analysis → Machine Learning → Visualization**

---

If CSVs are missing, the system auto-generates **synthetic data for the last 1 year** for 3 cities.

---

## 7. Installation

Follow the steps below to set up and run the project on your local machine.

---

### 7.1 Clone the Repository

```bash
git clone https://github.com/Keviinn1755/smart-city-insight.git
cd smart-city-insight
```
### 7.2 Create and Activate Virtual Environment (Recommended)

Creating a virtual environment keeps your project dependencies isolated.

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### 7.3 Install Required Dependencies

Minimum packages (basic functionality)

```bash
pip install streamlit pandas numpy scikit-learn prophet
```

## 8. Running the Application

Inside the project root folder, start Streamlit

```bash
streamlit run app.py
```

## 9. Author
**Name:** Ansari Akhtar (Ansari Saddam)  
**Role:** Data Analyst / Data Science Enthusiast 

##  Project Links

- **GitHub Repository:** https://github.com/Keviinn1755/smart-city-insight  
- **GitHub Profile:** https://github.com/Keviinn1755

