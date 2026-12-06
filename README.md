# India Weather Prediction Using Machine Learning

## Project Overview
This project predicts whether it will rain the next day in selected Indian cities using Machine Learning. It uses historical weather data and a Random Forest Classifier to make predictions.

The project also provides a Streamlit dashboard to display weather data and prediction results.

## Objectives
- To analyze historical Indian weather data.
- To clean and preprocess the weather dataset.
- To train a Machine Learning model.
- To predict whether it will rain tomorrow.
- To display results using charts and a dashboard.

## Features
- Indian city selection.
- Weather data visualization.
- Maximum temperature histogram.
- Rainfall histogram.
- Humidity histogram.
- Rain prediction for the next day.
- Prediction probability display.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Matplotlib
- Streamlit

## Dataset
The project uses historical weather data for Indian cities. The dataset is cleaned and processed before training the Machine Learning model.

## Project Structure
```text
Weather_Prediction_ML/
│
├── dataset/
│   ├── weather_daily.csv
│   └── cleaned_india_weather.csv
│
├── model/
│   ├── india_rain_prediction_model.pkl
│   └── rain_prediction_model.pkl
│
├── app.py
├── preprocess.py
├── train.py
├── visualization.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository
```bash
git clone https://github.com/deepakkumar-1965/Weather-Prediction-ML.git
```

### 2. Open the Project Folder
```bash
cd Weather-Prediction-ML
```

### 3. Install Required Libraries
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash

streamlit run app.py
```

The application will open in your browser.
<img width="860" height="705" alt="Screenshot 2026-12-06 191318" src="https://github.com/user-attachments/assets/8db5679c-bc5a-4390-a8e9-d08f2f454d62" />

## Prediction Output
The application displays:
- Selected Indian city.
- Weather input details.
- Rain prediction for tomorrow.
- Prediction probability.
<img width="928" height="541" alt="Screenshot 2026-12-06 191350" src="https://github.com/user-attachments/assets/63760475-c885-468b-a4d1-af1e8f96d6e8" />

## Conclusion
This project demonstrates how Machine Learning can be used to analyze historical weather data and predict rainfall. The Streamlit dashboard makes the results easy to understand.

## Disclaimer
This project is developed for educational purposes. Predictions are based on the trained model and historical dataset. They are not official weather forecasts.
