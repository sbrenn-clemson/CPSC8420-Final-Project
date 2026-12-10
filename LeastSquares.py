import numpy as np

def leastsquares(A, y):
    return np.linalg.solve(A.T @ A, A.T @ y)

def ridge(A, y, lam = 1.0):
    I = np.eye(A.shape[1])
    I[0,0] = 0
    return np.linalg.solve(A.T @ A + lam * I, A.T @ y)