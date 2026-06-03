# birch_clustering.py
from sklearn.cluster import Birch

def run_birch(X, n_clusters=3):
    model = Birch(n_clusters=n_clusters)
    labels = model.fit_predict(X)
    return labels, model
