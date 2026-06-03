import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, Birch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

# Load data or generate if DB not found
data = pd.DataFrame({
    'user_id': range(1, 51),
    'freq': np.random.randint(5, 30, 50),
    'avg_amt': np.random.uniform(50, 200, 50),
    'recency_days': np.random.uniform(0, 20, 50)
})

print("Data sample:")
print(data.head())

# Select features and scale
X = data[['freq', 'avg_amt', 'recency_days']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ========== KMeans ==========
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(data['freq'], data['avg_amt'], c=kmeans_labels, s=80, edgecolors='k', cmap='viridis')
plt.title("KMeans Clustering", fontsize=14, fontweight='bold')
plt.xlabel("Frequency")
plt.ylabel("Average Amount")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ========== DBSCAN ==========
dbscan = DBSCAN(eps=1.2, min_samples=3)
dbscan_labels = dbscan.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(data['freq'], data['avg_amt'], c=dbscan_labels, s=80, edgecolors='k', cmap='viridis')
plt.title("DBSCAN Clustering", fontsize=14, fontweight='bold')
plt.xlabel("Frequency")
plt.ylabel("Average Amount")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ========== BIRCH ==========
birch = Birch(n_clusters=4)
birch_labels = birch.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(data['freq'], data['avg_amt'], c=birch_labels, s=80, edgecolors='k', cmap='viridis')
plt.title("BIRCH Clustering", fontsize=14, fontweight='bold')
plt.xlabel("Frequency")
plt.ylabel("Average Amount")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ========== GridSearch (KMeans tuning) ==========
param_grid = {'n_clusters': [2, 3, 4, 5, 6]}
grid_search = GridSearchCV(KMeans(random_state=42), param_grid, cv=3)
grid_search.fit(X_scaled)

best_kmeans = grid_search.best_estimator_
grid_labels = best_kmeans.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(data['freq'], data['avg_amt'], c=grid_labels, s=80, edgecolors='k', cmap='viridis')
plt.title("GridSearch Best KMeans Clustering", fontsize=14, fontweight='bold')
plt.xlabel("Frequency")
plt.ylabel("Average Amount")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
