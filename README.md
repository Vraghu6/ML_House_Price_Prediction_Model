# House Price Prediction APP

This project predicts house prices using a machine learning regression model

# Project Overview

The goal of this project is to learn the basic machine learning workflows:

- Load Data
- Clean and prepare features
- Split data into training and testing sets
- train a regression model
- Evaluate model performance
- Save the trained model
- Build a simple Streamlit app for predictions

## Tech Stack

-Python

- Pandas
- NumPy
- Scikit-learn
- Random Forest Regressor
- Streamlit
- Joblib

## Features Used

The model predicuts house price based on:

- Area
- Number of bedrooms
- Number of bathrooms
- Age of house
- Garage availability

## How to Run

### 1. Create virtual environment

'''bash
python3 -m venv venv
source venv/in/activate

2. install dependencies
   pip install -r requirements.txt

3. train the model
   python src/train_model.py

4. Run the app
   Streamlit run app.py

Model
The project uses Random Forest Regressor.
Output
The app returns an estimated house price based on user input
limitations
This project uses a small sample dataset for learning purposes. A Real-world house price prediction system would need a much larger dataset with location, school district market trends, property condition, and historical sales data.

Future improvements

- Add real housing dataset
- Add location-based features
- Add model comparision
- Add feature importance chart
- Deploy app online
