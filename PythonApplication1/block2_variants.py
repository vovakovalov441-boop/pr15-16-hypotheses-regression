import numpy as np

NAME_A, NAME_B = "QuickSort", "MergeSort"
A = dict(n=60, mean=12.4, std=2.1)
B = dict(n=60, mean=14.1, std=1.8)
X_LABEL, Y_LABEL = "Array size X, thousand elements", "Run time Y, ms"


def regression_data(n=60):
    np.random.seed(42)
    x = np.random.uniform(50, 700, n)
    y = 1.5 + 0.025 * x + np.random.normal(0, 1.2, n)
    return x, y
