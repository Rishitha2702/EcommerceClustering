# main.py
import os
import pandas as pd
from data_loader import load_data
from kmeans_clustering import run_kmeans
from dbscan_clustering import run_dbscan
from birch_clustering import run_birch
from grid_clustering import GridClustering
import visualize as viz
from sklearn.preprocessing import StandardScaler

OUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')

def run_pipeline():
    df = load_data()
    print('\nData sample:')
    print(df.head())

    # Preprocessing
    X = df[['freq','avg_amt','recency_days']].copy()
    X = X.fillna(X.mean())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Save feature histograms
    viz.plot_feature_histograms(df, out_dir=OUT_DIR)

    # Elbow plot for K selection
    viz.plot_elbow(Xs, max_k=8, out_dir=OUT_DIR)

    # KMeans with chosen k=3
    labels_km, km_model = run_kmeans(Xs, 3)
    viz.plot_pca_scatter(Xs, labels_km, title='KMeans Clusters (k=3)', out_dir=OUT_DIR, save_name='kmeans_pca.png')
    viz.plot_silhouette(Xs, labels_km, out_dir=OUT_DIR)

    # DBSCAN
    labels_db, db_model = run_dbscan(Xs, eps=0.6, min_samples=5)
    viz.plot_pca_scatter(Xs, labels_db, title='DBSCAN Clusters', out_dir=OUT_DIR, save_name='dbscan_pca.png')
    viz.plot_silhouette(Xs, labels_db, out_dir=OUT_DIR)

    # Birch
    labels_birch, birch_model = run_birch(Xs, n_clusters=3)
    viz.plot_pca_scatter(Xs, labels_birch, title='Birch Clusters', out_dir=OUT_DIR, save_name='birch_pca.png')
    viz.plot_silhouette(Xs, labels_birch, out_dir=OUT_DIR)

    # Grid clustering
    gc = GridClustering(grid_size=4)
    labels_grid = gc.fit_predict(Xs)
    viz.plot_pca_scatter(Xs, labels_grid, title='Grid Clustering', out_dir=OUT_DIR, save_name='grid_pca.png')

    print('\nAll plots saved to', OUT_DIR)

if __name__ == '__main__':
    run_pipeline()
