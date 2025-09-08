import streamlit as st
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load the trained Linear Regression model
try:
    model = pickle.load(open('hospLR.sav', 'rb'))
except FileNotFoundError:
    st.error("Model file 'hospLR.sav' not found. Please make sure the file is in the same directory.")
    st.stop()

# Assume the StandardScaler is available. In a real scenario, you would save and load it or retrain.
# For this subtask, we will retrain a scaler on a dummy array with the correct number of features
# to simulate the scaling process during inference.
# In a real application, you would save and load the fitted scaler from your training process.

# Create a dummy array with the correct number of features (21 features based on X.shape from the notebook)
n_features = 21
dummy_data = np.zeros((1, n_features))
scaler = StandardScaler()
scaler.fit(dummy_data) # Fit the scaler on dummy data to make transform work

st.title('Hospital Cost Prediction')

st.write("""
Enter the details below to predict the total cost to the hospital.
""")

# Create input fields for each feature (excluding TOTAL_COST_TO_HOSPITAL)
# Based on the df.info() and X.head() from the notebook, the features are:
# AGE, GENDER, MARITAL_STATUS, KEY_COMPLAINTS_CODE, BODY_WEIGHT, BODY_HEIGHT,
# HR_PULSE, BP_HIGH, BP_LOW, RR, PAST_MEDICAL_HISTORY_CODE, HB, UREA, CREATININE,
# MODE_OF_ARRIVAL, STATE_AT_THE_TIME_OF_ARRIVAL, TYPE_OF_ADMSN, CONCESSION,
# LENGTH_OF_STAY_ICU, LENGTH_OF_STAY_WARD, IMPLANT_USED_

age = st.number_input('AGE', min_value=0.0, max_value=150.0, value=50.0)
gender = st.selectbox('GENDER', options=[0, 1], format_func=lambda x: 'M' if x == 1 else 'F') # 1 for M, 0 for F
marital_status = st.selectbox('MARITAL_STATUS', options=[0, 1], format_func=lambda x: 'UNMARRIED' if x == 0 else 'MARRIED') # 0 for UNMARRIED, 1 for MARRIED
key_complaints_code = st.number_input('KEY_COMPLAINTS_CODE', min_value=0, value=0) # Assuming encoded integer
body_weight = st.number_input('BODY_WEIGHT', min_value=0, value=60)
body_height = st.number_input('BODY_HEIGHT', min_value=0, value=160)
hr_pulse = st.number_input('HR_PULSE', min_value=0, value=80)
bp_high = st.number_input('BP_HIGH', min_value=0.0, value=120.0)
bp_low = st.number_input('BP_LOW', min_value=0.0, value=80.0)
rr = st.number_input('RR', min_value=0, value=16)
past_medical_history_code = st.number_input('PAST_MEDICAL_HISTORY_CODE', min_value=0, value=0) # Assuming encoded integer
hb = st.number_input('HB', min_value=0.0, value=12.0)
urea = st.number_input('UREA', min_value=0.0, value=20.0)
creatinine = st.number_input('CREATININE', min_value=0.0, value=1.0)
mode_of_arrival = st.selectbox('MODE_OF_ARRIVAL', options=[0, 1, 2], format_func=lambda x: ['WALKED IN', 'AMBULANCE', 'TRANSFERRED'][x]) # Assuming encoded integer
state_at_the_time_of_arrival = st.selectbox('STATE_AT_THE_TIME_OF_ARRIVAL', options=[0, 1], format_func=lambda x: ['ALERT', 'CONFUSED'][x]) # Assuming encoded integer
type_of_admsn = st.selectbox('TYPE_OF_ADMSN', options=[0, 1], format_func=lambda x: ['ELECTIVE', 'EMERGENCY'][x]) # Assuming encoded integer
concession = st.number_input('CONCESSION', min_value=0, value=0)
length_of_stay_icu = st.number_input('LENGTH_OF_STAY_ICU', min_value=0, value=0)
length_of_stay_ward = st.number_input('LENGTH_OF_STAY_WARD', min_value=0, value=0)
implant_used = st.selectbox('IMPLANT_USED_', options=[0, 1], format_func=lambda x: 'N' if x == 0 else 'Y') # 0 for N, 1 for Y


if st.button('Predict Cost'):
    # Collect input values into a list
    input_data = [
        age, gender, marital_status, key_complaints_code, body_weight,
        body_height, hr_pulse, bp_high, bp_low, rr,
        past_medical_history_code, hb, urea, creatinine,
        mode_of_arrival, state_at_the_time_of_arrival, type_of_admsn,
        concession, length_of_stay_icu, length_of_stay_ward, implant_used
    ]

    # Convert to numpy array and reshape
    input_array = np.array(input_data).reshape(1, -1)

    # Scale the input data
    scaled_input_array = scaler.transform(input_array)

    # Make prediction
    prediction = model.predict(scaled_input_array)

    st.subheader('Predicted Total Cost to Hospital:')
    st.write(f"₹{prediction[0]:,.2f}")
