
import streamlit as st
import pandas as pd
import joblib
import os

# --- Load Model and Preprocessor ---
# Ensure the path is correct relative to where the app.py will be executed (e.g., /app in Docker)
MODEL_PATH = "model.pkl"

# Load the model
# The loaded_model from MLflow is already a pyfunc model, which internally handles the pipeline
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file not found at {MODEL_PATH}. Please ensure model.pkl is in the deployment directory.")
    st.stop()

# --- Streamlit App Interface ---
st.set_page_config(page_title="Wellness Tourism Package Predictor", layout="centered")

st.title("🌴 Wellness Tourism Package Predictor")
st.markdown("Enter customer details to predict if they will purchase the Wellness Tourism Package.")

# --- Input Features ---
st.header("Customer Information")

# Row 1
col1, col2, col3 = st.columns(3)
with col1:
    age = st.slider("Age", 18, 70, 35)
    typeofcontact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
with col2:
    citytier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
with col3:
    gender = st.selectbox("Gender", ["Male", "Female"])
    maritalstatus = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Unmarried"])

# Row 2
col4, col5, col6 = st.columns(3)
with col4:
    numberofpersonvisiting = st.number_input("Number of Persons Visiting", 1, 10, 2)
    numberoftrips = st.number_input("Number of Trips Annually", 0, 20, 1)
with col5:
    preferredpropertystar = st.slider("Preferred Property Star", 3, 5, 4)
    passport = st.selectbox("Has Passport?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
with col6:
    owncar = st.selectbox("Owns Car?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    numberofchildrenvisiting = st.number_input("Number of Children Visiting (below 5)", 0, 5, 0)

# Row 3
col7, col8, col9 = st.columns(3)
with col7:
    monthlyincome = st.number_input("Monthly Income", 10000, 100000, 30000, step=1000)
    designation = st.selectbox("Designation", ["Manager", "Executive", "Senior Manager", "AVP", "VP", "President"])
with col8:
    pitchsatisfactionscore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
with col9:
    productpitched = st.selectbox("Product Pitched", ["Domestic", "International", "High Mountain", "Low Budget", "Deluxe", "Super Deluxe"])
    durationofpitch = st.number_input("Duration of Pitch (minutes)", 1, 60, 10)

# --- Predict Button ---
if st.button("Predict Purchase"):
    # Create a DataFrame from inputs
    input_data = pd.DataFrame({
        'Age': [age],
        'TypeofContact': [typeofcontact],
        'CityTier': [citytier],
        'Occupation': [occupation],
        'Gender': [gender],
        'NumberOfPersonVisiting': [numberofpersonvisiting],
        'PreferredPropertyStar': [preferredpropertystar],
        'MaritalStatus': [maritalstatus],
        'NumberOfTrips': [numberoftrips],
        'Passport': [passport],
        'OwnCar': [owncar],
        'NumberOfChildrenVisiting': [numberofchildrenvisiting],
        'Designation': [designation],
        'MonthlyIncome': [monthlyincome],
        'PitchSatisfactionScore': [pitchsatisfactionscore],
        'ProductPitched': [productpitched],
        'NumberOfFollowups': [0], # Assuming this is not an input feature for prediction
        'DurationOfPitch': [durationofpitch]
    })

    # Add a dummy CustomerID as it was in the original dataset but not used in prediction
    # The preprocessor handles its exclusion/passthrough
    input_data['CustomerID'] = 0 # Placeholder, as it's not a predictive feature

    # Reorder columns to match training data for consistent preprocessing
    # This is crucial for models that rely on feature order (e.g., after OneHotEncoding)
    # Get the original column order from X_train (or a similar reference if X_train is not directly available)
    # Assuming the model's pipeline expects features in a specific order consistent with X_train used during training
    expected_columns = ['CustomerID', 'Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 
                        'Occupation', 'Gender', 'NumberOfPersonVisiting', 'PreferredPropertyStar',
                        'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar',
                        'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome',
                        'PitchSatisfactionScore', 'ProductPitched', 'NumberOfFollowups']
    
    # Ensure all expected columns are present, fill missing with default/0 if necessary
    for col in expected_columns:
        if col not in input_data.columns:
            input_data[col] = 0 # Or a sensible default for the feature

    input_data = input_data[expected_columns]

    # Make prediction
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)[:, 1]

    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.success(f"The customer is likely to purchase the Wellness Tourism Package! (Probability: {prediction_proba[0]:.2f})")
    else:
        st.info(f"The customer is not likely to purchase the Wellness Tourism Package. (Probability: {prediction_proba[0]:.2f})")


st.markdown("""
---
**Note:** This is a predictive model. Actual results may vary.
""")
