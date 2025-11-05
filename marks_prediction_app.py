import streamlit as st
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Marks Prediction", layout="wide", page_icon="🤖")

st.title("🤖 Student Marks Predictor")
st.write("Enter the Number of Hours Studied(1-10) and **Click Predict** To See The Predicted Marks.")

# Load the pre-trained model
def load_model(path: str = "model.pkl"):
    with open(path, "rb") as file:
        model = pickle.load(file)
    return model

# Load the model
try:
    model =load_model("model.pkl")
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'model.pkl' is in the working directory.")
    st.stop()
except Exception as e:
    st.error("An error occurred while loading the model.")
    st.exception(e)
    st.stop()    

# Input for hours studied (int/float between 1 and 10)
hours = st.number_input(
    label = "Enter Hours Studied (1-10):",
    min_value =1.0,
    max_value =10.0,
    step =0.1, # step size
    value=1.0, # default value
    format="%.1f"
)

# Predict button
if st.button("Predict"):
    try:
        # Reshape input for prediction
        X = np.array([[hours]], dtype=float)
        # Make prediction
        predicted_marks = model.predict(X)
        # Display the predicted marks
        st.success(f"Predicted Marks: {predicted_marks[0]:.1f}")
        st.write("**Note:** This is a simple linear regression model and may not account for all factors affecting student performance.")
    except Exception as e:
        st.error("An error occurred during prediction.")
        st.exception(e)