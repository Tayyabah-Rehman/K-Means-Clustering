<div style="background: linear-gradient(135deg, #1a1a2e, #0f3460); border-radius: 12px; padding: 2rem; color: white; font-family: monospace;">

<h1 style="color:#fff; margin:0 0 6px 0;">🛍️ Customer Segmentation</h1>
<h3 style="color:#9FE1CB; margin:0 0 12px 0; font-weight:400;">K-Means Clustering — Mall Customers Analysis</h3>
<p style="color:rgba(255,255,255,0.55); margin: 0 0 18px 0;">Machine Learning · Task 6 &nbsp;|&nbsp; Tayyabah Rehman &nbsp;|&nbsp; MPhil Artificial Intelligence &nbsp;|&nbsp; May 2026</p>

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=for-the-badge)

</div>

---

## 📋 Project Summary

| | |
|---|---|
| **Dataset** | Mall Customers (200 samples, 5 features) |
| **Goal** | Segment customers by spending habits using K-Means clustering |
| **Algorithm** | `KMeans` — unsupervised learning (no labels needed) |
| **Optimal k** | **5 clusters** — confirmed by both Elbow Method and Silhouette Score |
| **Best Silhouette** | `0.5547` at k=5 |
| **Features Used** | Annual Income (k$) · Spending Score (1–100) |
| **Output** | 2D & 3D cluster plots + elbow curve + silhouette curve |

---

## 🔍 Cluster Segments Identified

| Cluster | Label | Avg Income | Avg Score | Size | Business Insight |
|---------|-------|-----------|-----------|------|-----------------|
| **0** | Average Customers | $55k | 50 | 81 | Mainstream — target with standard offers |
| **1** | 🌟 VIP / High Value | $86k | 82 | 39 | Priority target — premium loyalty programs |
| **2** | 💸 Impulsive Buyers | $26k | 79 | 22 | Low income but high spending — flash sales |
| **3** | 💼 Potential Converts | $88k | 17 | 35 | High income, low spend — needs engagement |
| **4** | 💰 Budget Conscious | $26k | 21 | 23 | Low income + low spending — discount offers |

---

## 📊 Optimal k Selection

| Method | Suggested k | Score |
|--------|-------------|-------|
| **Elbow Method** | k = 5 | Inertia drop flattens after k=5 |
| **Silhouette Score** | k = 5 | Best score = `0.5547` ✅ |

> Both methods **converge at k = 5**, confirming strong natural cluster separation in the data.

---

## 🗺️ Pipeline Overview

```
Load Mall Customers CSV  →  Select Features (Income, Spending Score)
                        →  StandardScaler normalization
                        →  Elbow Method (k = 1 to 14)
                        →  Silhouette Score (k = 2 to 14)
                        →  Train KMeans (optimal k = 5)
                        →  2D Scatter Plot + 3D Scatter Plot
                        →  Cluster Interpretation & Business Insights
```

---

## 📦 Dataset Source

> Loaded directly from GitHub Gist — no manual download needed.

```python
url = 'https://gist.githubusercontent.com/pravalliyaram/5c05f43d2351249927b8a3f3cc3e5ecf/raw/Mall_Customers.csv'
df = pd.read_csv(url)
# Shape: (200, 5)
# Columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
```

| Feature | Description |
|---------|-------------|
| `CustomerID` | Unique identifier (dropped before clustering) |
| `Gender` | Male / Female (not used in 2D clustering) |
| `Age` | Customer age in years |
| `Annual Income (k$)` | Annual income in thousands of dollars |
| `Spending Score (1-100)` | Mall-assigned spending behavior score |

---

## 🔧 Methodology

### 1️⃣ Data Preparation & Scaling
```python
# Select features for 2D clustering
df_cluster = df[['Annual Income (k$)', 'Spending Score (1-100)']].copy()

# Standardize features
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_cluster)
# Scaled shape: (200, 2)
```

### 2️⃣ Elbow Method
```python
inertia = []
for k in range(1, 15):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_scaled)
    inertia.append(kmeans.inertia_)

plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
# Elbow observed at k = 5
```

### 3️⃣ Silhouette Score
```python
silhouette_scores = []
for k in range(2, 15):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(df_scaled)
    score = silhouette_score(df_scaled, labels)
    silhouette_scores.append(score)

plt.savefig('silhouette_scores.png', dpi=300, bbox_inches='tight')
# Best score: 0.5547 at k = 5
```

### 4️⃣ Train Final Model (k = 5)
```python
kmeans_final = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(df_scaled_2d)

# Inverse transform to recover original-scale cluster centers
centers = scaler_2d.inverse_transform(kmeans_final.cluster_centers_)
```

### 5️⃣ 2D Visualization
```python
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c=df['Cluster'], cmap='viridis', s=50, alpha=0.7)
plt.scatter(centers[:, 0], centers[:, 1],
            c='red', s=200, marker='X', label='Cluster Centers')
plt.savefig('customer_segments_2d.png', dpi=300, bbox_inches='tight')
```

### 6️⃣ 3D Visualization (Age + Income + Spending Score)
```python
from mpl_toolkits.mplot3d import Axes3D

df_cluster_3d = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].copy()
# Scaled and clustered separately
plt.savefig('customer_segments_3d.png', dpi=300, bbox_inches='tight')
```

---

## 🔍 Cluster Interpretation

```
Cluster 0 — Average Customers      (n=81): Income=$55k, Score=50
            → Largest group; respond to standard promotions

Cluster 1 — VIP / High Value       (n=39): Income=$86k, Score=82
            → Best customers; invest in premium loyalty programs

Cluster 2 — Impulsive Buyers       (n=22): Income=$26k, Score=79
            → High spenders despite low income; target with flash sales

Cluster 3 — Potential to Convert   (n=35): Income=$88k, Score=17
            → High earners who rarely spend; needs re-engagement

Cluster 4 — Budget Conscious       (n=23): Income=$26k, Score=21
            → Low income + low spending; target with discount offers
```

---

## ⚠️ Limitations & Future Work

| Limitation | Potential Fix |
|------------|---------------|
| Gender not used in 2D clustering | Encode and include for richer segmentation |
| K-Means assumes spherical clusters | Try DBSCAN or Gaussian Mixture Models |
| Only 2 features in primary model | Use all 4 features with PCA for dimensionality |
| Static k=5 choice | Validate with Gap Statistic or Davies-Bouldin Index |

---

## 📁 Project Structure

```
kmeans-customer-segmentation/
│
├── Task6_ML_Tayyabah_Rehman.ipynb   # Main Jupyter Notebook
├── elbow_method.png                  # Elbow curve plot (300 DPI)
├── silhouette_scores.png             # Silhouette score plot (300 DPI)
├── customer_segments_2d.png          # 2D cluster scatter (300 DPI)
├── customer_segments_3d.png          # 3D cluster scatter (300 DPI)
├── Task6_Description.docx            # Written task description
└── README.md                         # This file
```

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/kmeans-customer-segmentation.git
cd kmeans-customer-segmentation
```

### 2. Install Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### `requirements.txt`
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

---

## ▶️ How to Run

**Option A — Jupyter Notebook**
```bash
jupyter notebook Task6_ML_Tayyabah_Rehman.ipynb
```
Run all cells: **Kernel → Restart & Run All**

**Option B — Google Colab**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16He0pdmQK-KJC-J93vJB7rSZio2uOFdB)

> Dataset loads automatically from GitHub Gist — no local files needed.

---

## 🧰 Tools & Libraries

| Tool | Version | Purpose |
|------|---------|---------|
| `pandas` | ≥1.3 | Data loading and manipulation |
| `numpy` | ≥1.21 | Numerical operations |
| `scikit-learn` | ≥0.24 | KMeans, silhouette_score, StandardScaler |
| `matplotlib` | ≥3.4 | Elbow, silhouette, 2D & 3D scatter plots |
| `seaborn` | ≥0.11 | Enhanced plot styling |
| `jupyter` | ≥1.0 | Interactive notebook environment |

---

## 👩‍💻 Author

**Tayyabah Rehman**
MPhil Artificial Intelligence · Machine Learning Task 6 · May 2026

---

<div align="center">⭐ If you found this useful, give it a star!</div>
