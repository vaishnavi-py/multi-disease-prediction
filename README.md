# Multi Disease Prediction (HealthCure)

A Flask-based multi-modal AI web application for multi-disease prediction and healthcare decision support.

## Overview
HealthCure predicts six diseases using machine learning and deep learning:

- Tabular models: Diabetes, Breast Cancer, Heart Disease
- Image models (CNN): Pneumonia, COVID-19, Brain Tumor

For image-based diseases, the system also generates Grad-CAM heatmaps to show which regions of the scan influenced the prediction, along with simple precaution and prevention notes.

Academic demonstration only. This is not a medical diagnosis tool.

## Features
- Single web dashboard for all disease modules
- Clinical number input for diabetes, breast cancer, and heart disease
- Image upload for pneumonia, COVID-19, and brain tumor
- Grad-CAM visual explanation for image predictions
- Result pages with patient details and guidance notes

## Tech Stack
- Backend: Python, Flask
- ML (tabular): scikit-learn, joblib
- DL (images): TensorFlow / Keras, CNN, VGG16-based brain tumor model
- Vision utils: OpenCV, NumPy, imutils
- Frontend: HTML, CSS

## Project Structure
- app.py - Main Flask application
- requirements.txt - Python dependencies
- models/ - Trained model files
- templates/ - HTML pages (forms and results)
- static/ - CSS, icons, images, uploads

## How to Run
1. Clone the repository:
   git clone https://github.com/vaishnavi-py/multi-disease-prediction.git
   cd multi-disease-prediction

2. Optional: create a virtual environment
   python -m venv venv
   venv\Scripts\activate

3. Install dependencies:
   pip install -r requirements.txt

4. Make sure trained models are present in the models folder

5. Run the app:
   python app.py

6. Open in browser:
   http://127.0.0.1:5000

## Models Used
- Diabetes - Numerical data - Classical ML model (.sav)
- Breast Cancer - Numerical data - sklearn model (.pkl)
- Heart Disease - Numerical data - sklearn model
- Pneumonia - Chest X-ray - CNN (.h5)
- COVID-19 - Chest scan - CNN (.h5)
- Brain Tumor - Brain MRI - VGG16-based CNN with Grad-CAM (.h5)

## Disclaimer
This project is built for academic and educational purposes only. Predictions must not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Team
Team 23PB19
Keshav Memorial Engineering College
Department of Computer Science and Engineering (AI and ML)
