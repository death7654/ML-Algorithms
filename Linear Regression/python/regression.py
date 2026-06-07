'''
This is so we can compare results from SciKit Learn
'''
# import data set
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

dataset = load_diabetes()
model = LinearRegression()

model.fit(dataset.data, dataset.target)

print(model.coef_)