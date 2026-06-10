from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset and fit model
dataset = load_diabetes()
model = LinearRegression()
model.fit(dataset.data, dataset.target)
predictions = model.predict(dataset.data)
mse_score = mean_squared_error(dataset.target, predictions)


print(model.coef_)
print(f"Scikit-Learn Perfect Target MSE: {mse_score:.6f}")