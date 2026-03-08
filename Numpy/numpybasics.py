from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
import os


base_dir = os.path.dirname(os.path.dirname(__file__))
data_dir = os.path.join(base_dir, 'Numpy', 'data.csv')

df = pd.read_csv(data_dir)

df = pd.DataFrame()

df.isnull()
print(df)


data_array = df.to_numpy()  # converting data to numpy array

#print(data_array.dtype) # tocheck data type of array

# print(df.head())

np.isnan(data_array)
data_array[np.isnan(data_array)] = np.nanmean(data_array) # replacing nan values to mean of column

high_calories = data_array[data_array[:, 3] >400]


# print(data_array)
# uni = np.unique(data_array)
# print(uni)

# flat = data_array.flatten()  # turning array to 1D
#print(data_array.T) # to change row to <-> columns

# data_array.T        ##Transpose -> switch rows with columns
#data_array.reshape()  change shape of data used to convert flat data to matrix
#print(data_array+50)  broadcasting

# print(flat)


x = data_array[:, :-1]  # : -> all rows , : -1 -> columns except last column = features
y = data_array[:, -1] # -> all rows , -1 -> only last column = target

mean = np.mean(x, axis= 0) # mean of columns , axis =0 -> as per feature columns 

std = np.std(x, axis=0)  # standard deviation of columns , axis =0 -> as per feature columns

x_scaled = (x - mean)/ std  # standardization for easy scaling

outlier = np.abs(x_scaled) > 3 # outliers can be removed to improve data


# print(x_scaled)
#mck = np.dot(x,y) matrix multiplication shape should be same

W = np.random.rand(3)
b  = np.random.rand()

prediction = x @ W + b # predicting using linear regression
# print (prediction)

# print(mean)




