from sklearn.datasets import load_iris
import pandas as pd

dataset = load_iris()
dataframe = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
dataframe['target'] = dataset.target
print(dataframe)
dataframe.to_csv('breast_cancer.csv')