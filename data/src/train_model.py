# import pandas to read and work with tabular data
import pandas as pd 

# import train_test_split to divide data into training and testing parts 
from sklearn.model_selection import train_test_split

# Import RanfomForestRegressor, which is the Ml model we will use for prediction
from sklearn.ensemble import RandomForestRegressor

#Import metrics to check how well model is performing 

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

import os

#define the path where out dataset is stored 

Data_path = 'data/house_data.csv'

Model_path = 'models/house_price_model.pkl'


#read the CSV dataset into pandas DataFrame 
#A DataFrame is like a Excel table inside Python 
df = pd.read_csv(Data_path)

#print the first 5 rows of the dataset 
#this helps us verify that the data loaded correctly 
print(df.head())

#Separate input features from the target values 
#Features are the columns used to make predictions 
X = df[['area', 'bedrooms', 'bathrooms', 'age', 'garage']]

#Target is the value we want to predict 
#Here, we want to predict house price 
y = df['price']

#Split the data into training and testing datasets
#80% of the data is used for training 
#20% of the data is used for testing 
#random_state=42 ensures we get the same split every time 
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

#Create a random Forest Regression model 
#n_estimators = 100 means the model will use 100 decisions trees
#random_state = 42 make the result reproducible 
model = RandomForestRegressor(n_estimators=100, random_state=42)

#train the model using the training data
#The model learns the relationship betwenn features and price 
model.fit(X_train, y_train)

#use the trained model to predict prices for the test data
y_pred = model.predict(X_test)

#Calculate Mean Absolute Error 
#This tells us the average prediction error in dollars 
mae = mean_absolute_error(y_test,y_pred)

#calulate Mean Squared Error
#This penalizes bigger errors more strongly 
mse = mean_squared_error(y_test, y_pred)

#Calculate R2 Score
#R2 tellsus how well the model explains the traget variable 
#closer to 1 is better 
r2 = r2_score(y_test, y_pred)

#print models performance 

print(f'Mean Absolute Error: {mae}')
print(f'Mean Squared Error: {mse}')
print(f'R2 Score: {r2}')

#create the models folder if it does not already exits 
os.makedirs('models', exist_ok=True)

#Save the trained model to a .pkl file 
#This allows us to reuse the model in the Streamlit app without retraining 
joblib.dump(model, Model_path)

#Confirm that the model was saved 
print(f'Model saved to: {Model_path}')