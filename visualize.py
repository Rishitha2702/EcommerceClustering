# visualize.py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os
from sklearn.cluster import KMeans

def ensure_out_dir(out_dir):
    os.makedirs(out_dir, exist_ok=True)

def plot_feature_histograms(df, out_dir='outputs'):
    ensure_out_dir(out_dir)
    cols = [c for c in df.columns if c not in ('user_id',)]
    for c in cols:
        plt.figure(figsize=(6,4))
        plt.hist(df[c].dropna(), bins=30)
        plt.title(f'Histogram of {c}')
        plt.xlabel(c)
        plt.ylabel('Count')
        p = os.path.join(out_dir, f'hist_{c}.png')
        plt.savefig(p, bbox_inches='tight', dpi=150)
        plt.show()

def plot_elbow(X, max_k=10, out_dir='outputs'):
    ensure_out_dir(out_dir)
    distortions = []
    for k in range(1, max_k+1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        distortions.append(km.inertia_)
    plt.figure(figsize=(8,5))
    plt.plot(range(1, max_k+1), distortions, marker='o')
    plt.title('Elbow Method (Inertia vs k)')
    plt.xlabel('k'); plt.ylabel('Inertia')
    plt.grid(True)
    p = os.path.join(out_dir, 'elbow.png')
    plt.savefig(p, bbox_inches='tight', dpi=150)
    plt.show()

def plot_silhouette(X, labels, out_dir='outputs'):
    ensure_out_dir(out_dir)
    unique_labels = set(labels)
    if len(unique_labels) > 1 and len(unique_labels - {-1}) >= 1:
        try:
            score = silhouette_score(X, labels)
            print('Silhouette score:', score)
        except Exception as e:
            print('Silhouette calculation error:', e)
    else:
        print('Silhouette score not applicable (1 or fewer clusters, or only noise).')

def plot_pca_scatter(X, labels, title='Clusters (PCA 2D)', out_dir='outputs', save_name='pca_clusters.png'):
    ensure_out_dir(out_dir)
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)
    plt.figure(figsize=(7,6))
    unique = sorted(set(labels))
    for lab in unique:
        mask = (labels == lab)
        plt.scatter(X2[mask,0], X2[mask,1], label=str(lab), alpha=0.7, marker='x')
    plt.legend(title='Cluster')
    plt.title(title)
    plt.xlabel('PC1'); plt.ylabel('PC2')
    plt.grid(True)
    path = os.path.join(out_dir, save_name)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.show()
