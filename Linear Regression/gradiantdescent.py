# the general goal  is we want to minimize 1/2(h(x) - y)^2
# h(x) = x0θ0 + x1θ1 + x2θ2 ... _ xnθn
# if there are n dimensions there will be n+1 since x0 is considered to be a constant

# import data set
from sklearn.datasets import load_diabetes
import numpy as np
import random

def get_regression(X, y, max_iters = 1000, learning_rate = 0.6):

  y = y.reshape(-1, 1)

  dimensions = X.shape[1]
  entities = X.shape[0]

  theta = np.random.randn(dimensions + 1, 1)
  X_bias = np.c_[np.ones(entities), X]
  for _ in range(max_iters):
    # when we update theta we update the entire array, basiclly theta = theta - (alpha * gradiant), where alpha is the learning rate 
    h = X_bias @ theta # h(x) function

    # general formula is 1 / n * (target - (h - y))
    gradient = (1 / entities) * (X_bias.T @ (h - y))
    theta = theta - ( learning_rate * gradient ) 

  return theta.flatten()


# initialize dataset
dataset = load_diabetes()
x = dataset.data
y = dataset.target


# split the data into train and test sets
entities = dataset.data.shape[0]
indices = np.arange(entities)
np.random.shuffle(indices)

# get the training size
train_size = int(0.7 * entities)

# pick the training and testing data at random
train_idx = indices[:train_size]
test_idx = indices[train_size:]

# initialize random varaibles
slope_guess = random.random() * 1000 // 1
intercept_guess = random.random() * 1000 // 1

X_train, X_test = dataset.data[train_idx], dataset.data[test_idx]
y_train, y_test = dataset.target[train_idx], dataset.target[test_idx]


output = get_regression(X = X_train, y = y_train)

X_b = np.c_[np.ones(X_train.shape[0]), X_train]
y_b = y_train.reshape(-1, 1)

theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y_b

print("Normal Equation Result:")
print(theta_best.flatten())

X_test_bias = np.c_[np.ones(X_test.shape[0]), X_test]
y_test_column = y_test.reshape(-1, 1)

# Get Predictions
predictions = X_test_bias @ output.reshape(-1, 1)

# Calculate R-squared
rss = np.sum((predictions - y_test_column) ** 2) # Residual sum of squares
tss = np.sum((y_test_column - np.mean(y_test_column)) ** 2) # Total sum of squares

r2_percentage = (1 - (rss / tss)) * 100


# Use the actual predictions vector
for i in range(5):
    print(f"Predicted: {predictions[i][0]:.2f} | Actual: {y_test[i]:.2f}")


print(f"Model Accuracy (R2 Score): {r2_percentage:.2f}%")




