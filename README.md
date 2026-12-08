# Customer Segmentation (RFM, K-Means & DBSCAN)

An unsupervised machine learning project that segments retail customers from `online_retail_II.csv` using **RFM analysis**, **K-Means**, **DBSCAN**, and **PCA**.

## Key Steps
- **Data Cleaning:** Removed missing `Customer ID`s, canceled invoices (`C`), and non-positive quantities/prices (397,885 cleaned rows; 4,338 customers).
- **Feature Engineering:** Computed **Recency**, **Frequency**, and **Monetary** (RFM) metrics per customer.
- **Preprocessing:** Applied log transformation (`np.log1p`) and `StandardScaler`.
- **Clustering & Visualization:** Grouped customers using **K-Means** (`k=4`) and **DBSCAN** (`eps=0.4`, `min_samples=10`), then visualized clusters in 2D with **PCA** (93.86% variance explained).

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib

## Run
Place `online_retail_II.csv` in the project folder and run the notebook in Jupyter Notebook or Google Colab.
