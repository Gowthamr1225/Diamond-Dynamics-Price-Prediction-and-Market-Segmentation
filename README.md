# 💎 Diamond Dynamics: Price Prediction & Market Segmentation

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-yellow.svg)
![Web App](https://img.shields.io/badge/Deployment-Streamlit-red.svg)

## 📌 Executive Summary
**Diamond Dynamics** is an end-to-end data science project that bridges predictive analytics with strategic market classification. By applying a dual-pronged machine learning approach, this project accurately forecasts the market value of diamonds (in INR) while categorizing them into distinct, data-driven market segments based purely on their physical characteristics.

Designed with an asset valuation framework in mind, this solution provides a scalable method for pricing high-value commodities without manual appraisal. Furthermore, the clustered output data is structured for seamless ingestion into enterprise BI tools (like Power BI or Tableau) to drive executive dashboarding and market intelligence reporting.

## 🚀 Project Workflow

### 1. Data Processing & Engineering
* **Data Cleansing:** Addressed dataset anomalies through systematic deduplication and handled highly skewed commodity distributions using the **Interquartile Range (IQR)** method to remove extreme statistical outliers.
* **Skewness Treatment:** Applied logarithmic transformations (`np.log1p`) to skewed continuous variables (Price, Carat) to normalize distributions.
* **Feature Engineering:** Derived strategic business metrics including `Volume`, `Dimension Ratio`, `Price per Carat`, and dynamic USD-to-INR conversions.
* **Feature Selection:** Mathematically validated the most predictive features using a 4-step process: Correlation Matrix, Variance Inflation Factor (VIF), XGBoost Feature Importance, and Recursive Feature Elimination (RFE).

### 2. Predictive Analytics (Valuation)
Built and evaluated multiple supervised learning models to predict asset prices based on physical specifications.
* **Traditional ML Models:** Linear Regression, Decision Tree, Random Forest, XGBoost, and K-Nearest Neighbors (KNN).
* **Deep Learning:** Developed an Artificial Neural Network (ANN) using **TensorFlow/Keras** to capture complex, non-linear relationships.
* **Evaluation Metrics:** Strictly evaluated using MAE, MSE, RMSE, and R² Scores to ensure valuation accuracy.

### 3. Market Segmentation (Clustering)
Implemented unsupervised learning to discover natural groupings within the market, independent of the asset's price tag.
* **K-Means Clustering:** Grouped diamonds into strategic tiers using the Elbow Method and Silhouette Scores to determine optimal groupings.
* **Dimensionality Reduction:** Applied **Principal Component Analysis (PCA)** to visualize multi-dimensional clusters in a 2D space.
* **Market Tiers Identified:** 1. *Affordable Small Diamonds*
  2. *Mid-range Balanced Diamonds*
  3. *Premium Heavy Diamonds*

### 4. Interactive Deployment
Deployed the best-performing models via a **Streamlit Web Application**, allowing users to input asset specifications and receive real-time price valuations and market segment classifications.

## 🛠️ Technology Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, XGBoost
* **Deep Learning:** TensorFlow, Keras
* **Model Deployment:** Streamlit, Pickle