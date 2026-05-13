# these contain helper functions to determine accuracy etc...
import numpy as np

def get_r2_score(theta, X, y):
    # Add bias to X (if not already added)
    X_b = np.c_[np.ones(X.shape[0]), X]
    y_true = y.reshape(-1, 1)
    
    # Get predictions: y_hat = X * theta
    predictions = X_b @ theta.reshape(-1, 1)
    
    # Calculate R-squared
    rss = np.sum((predictions - y_true) ** 2)
    tss = np.sum((y_true - np.mean(y_true)) ** 2)
    
    return (1 - (rss / tss)) * 100