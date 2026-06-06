from sklearn.datasets import load_diabetes
import pandas as pd

diabetes = load_diabetes()
dataframe = pd.DataFrame(data=diabetes.data, columns=diabetes.feature_names)
dataframe['target'] = diabetes.target
print(dataframe)
dataframe.to_csv('diabetes.csv')