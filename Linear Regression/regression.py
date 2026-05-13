# the general goal  is we want to minimize 1/(2m) (h(x) - y)^2
# h(x) = x0θ0 + x1θ1 + x2θ2 ... _ xnθn
# if there are n dimensions there will be n+1 since x0 is considered to be a constant

# import data set
from sklearn.datasets import load_diabetes
import numpy as np
import random

# helper functions
from helperfunctions import get_r2_score

def get_regression(X, y, max_iters = 100000, learning_rate = 3, decay = 0.01, l2_lambda = 0.01):

  y = y.reshape(-1, 1)

  dimensions = X.shape[1]
  entities = X.shape[0]

  theta = np.random.randn(dimensions + 1, 1)
  X_bias = np.c_[np.ones(entities), X]
  for i in range(max_iters):
    # when we update theta we update the entire array, basiclly theta = theta - (alpha * gradiant), where alpha is the learning rate 
    h = X_bias @ theta # h(x) function

    # standard gradient 
    gradient = (1 / entities) * (X_bias.T @ (h - y))
    
    reg_term = (l2_lambda / entities) * theta
    reg_term[0] = 0

    # decaying the learning rate allows us to take larger steps when we are far away from the to optimal solutiona and smaller steps when we are close

    # general formula is 1 / n * (target - (h - y))
    gradient = gradient + reg_term

    # decay the learning rate
    current_lr = learning_rate / (1 + decay * i) 
    theta = theta - ( current_lr * gradient ) 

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

# bias values
X_b = np.c_[np.ones(X_train.shape[0]), X_train]
y_b = y_train.reshape(-1, 1)


# regression based on the normal equaltions
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y_b

print("Batch Gradient Descent Results")
print(output)

print("Normal Equation Result:")
print(theta_best.flatten())

# Accuracy for Gradient Descent
gd_accuracy = get_r2_score(output, X_test, y_test)

# Accuracy for Normal Equation
ne_accuracy = get_r2_score(theta_best, X_test, y_test)

print(f"Gradient Descent R2: {gd_accuracy:.2f}%")
print(f"Normal Equation R2:  {ne_accuracy:.2f}%")



