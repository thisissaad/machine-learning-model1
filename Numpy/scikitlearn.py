from sklearn.linear_model import LinearRegression 
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import os

base_dir = os.path.dirname(os.path.dirname(__file__))
data_dir = os.path.join(base_dir, 'Numpy', 'data.csv')

df = pd.read_csv(data_dir)
print(df.head(5))

########## EDA - Data analysis #############
print(df.duplicated().sum())
print(df.describe())

# print(df.isnull().sum())  # find total null values in columns

##################################### Data cleaning ################################################
df["Calories"] = df["Calories"].fillna(df['Calories'].mean())



df = df.drop_duplicates()

############ Removing outliers ############

Q1 = df["Calories"].quantile(0.25)
Q3 = df['Calories'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR
df = df[(df['Calories']>= lower) & (df['Calories']<= upper)]
print(df.describe())

#############Data training ###############
arr = df.to_numpy()



X = arr[:, :-1] #feature
y = arr[:, -1]  # target

#data splitting b/w test & train

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2 , random_state=42)

#################Feature scaling ##############
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(X_train)
x_test_scaled = scaler.transform(X_test)

############# model selection ###########
model = RandomForestRegressor(random_state=42)

############### model training ############
model.fit(x_train_scaled, y_train)

############## model testing ########
prediction = model.predict(x_test_scaled)
mse = mean_squared_error(y_test, prediction)
mae = mean_absolute_error(y_test, prediction)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, prediction)
print("Prediction : ", prediction)
print("Actual result: ",y_test)
print("Mse: ", mse)
print ("MAE: ", mae)
print ("Rmse: ",rmse)
print("Accuracy: ",r2) 

            


