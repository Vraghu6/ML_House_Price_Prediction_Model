#import Streamlit to build web application 
import streamlit as st 

##Import joblib to load the saved Ml model 
import joblib 

#Import pandas to structure input data for prediction 
import pandas as pd

#Set the title of the web app 
st.title("House Price Prediction App")

#Add a short desctipion for the user
st.write("Enter house details below to preduct the estimated house price.")

#Load th trained model from the models folder 
#This model was created by running src/train_model.py
model = joblib.load("models/house_price_model.pkl")

#Create an input box for house area
#min_value prevents invalid negative or zero values 
area = st.number_input("Area in square feet", min_value=500, max_value=10000, value=1500)

#create an input box for number of bedrooms
bedrooms = st.number_input("Number of bedrooms", min_value=1, max_value=10, value=3)

#Create an input box for number of bathrooms
bathrooms = st.number_input("Number of bathrooms", min_value=1, max_value=10, value=2)

#Create an input box for house age
age = st.number_input("Age of the house in years", min_value=0, max_value=100, value=10)

#Create a dropdown for garbage availability
garage = st.selectbox("Does the house have a garage?", options=["No", "Yes"])

#Convert garage text into numeric value 
#Machine learning models need numbers, not text 
garage_value = 1 if garage == "Yes" else 0

#Create a button to trigger prediction 
if st.button("Predict Price"):
    #Create a DataFrame using the user's input
    #The column names must match the training data column names exactly 
    input_data = pd.DataFrame({
        'area': [area],
        'bedrooms': [bedrooms],
        'bathrooms': [bathrooms],
        'age': [age],
        'garage': [garage_value]
    })

    #Use the loaded model to make a prediction based on user input 
    prediction = model.predict(input_data)

    #Extract the first predicted value
    predicted_price = prediction[0]
    
    #Display the predicted price in currency format 
    st.success(f"Estimated House Price: ${predicted_price:,.2f}")