# grid_clustering.py
import numpy as np
from collections import defaultdict

class GridClustering:
    def __init__(self, grid_size=4):
        self.grid_size = grid_size

    def fit_predict(self, X):
        X = np.asarray(X)
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        # Create bin edges for each dimension
        bins = [np.linspace(mins[d], maxs[d], self.grid_size+1) for d in range(X.shape[1])]
        labels = [-1]*len(X)
        grid_map = defaultdict(list)
        for i, x in enumerate(X):
            idx = tuple(int(np.digitize(x[d], bins[d]) - 1) for d in range(X.shape[1]))
            grid_map[idx].append(i)
        lab = 0
        for members in grid_map.values():
            lab += 1
            for m in members:
                labels[m] = lab
        return np.array(labels)
