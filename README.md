# 📊 Customer Churn Prediction System

A Machine Learning web application that predicts whether a telecom customer is likely to churn using a Random Forest Classifier. The application provides an interactive web interface built with Flask and visualizes model insights through feature importance and a confusion matrix.

---

## 🚀 Features

- Predict customer churn
- Confidence score for every prediction
- Interactive confidence progress bar
- Feature Importance visualization
- Confusion Matrix visualization
- Responsive Flask web interface
- Random Forest Machine Learning model

---

## 🛠️ Tech Stack

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- HTML
- CSS

---

## 📂 Project Structure

```
Customer-Churn-Predictor
│
├── data
│   └── Customer-Churn.csv
│
├── model
│   ├── churn_model.pkl
│   └── encoders.pkl
│
├── screenshots
│   ├── home.png
│   ├── prediction.png
│   └── analytics.png
│
├── static
│   ├── style.css
│   ├── feature_importance.png
│   └── confusion_matrix.png
│
├── templates
│   └── index.html
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## 📈 Model Performance

- Algorithm: Random Forest Classifier
- Accuracy: **79.56%**
- Dataset: IBM Telco Customer Churn

---

## 📷 Screenshots

### Home Page

![Home](screenshots/home.png)

---

### Prediction

![Prediction](screenshots/prediction.png)

---

### Analytics

![Analytics](screenshots/analytics.png)

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository-url>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the training script

```bash
python train_model.py
```

Start the Flask application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

---

## 🎯 Future Improvements

- XGBoost implementation
- LightGBM model
- SHAP Explainability
- User Authentication
- Cloud Deployment
- Docker Support
- REST API

---

## 👨‍💻 Author

**Himanshu Verma**

**Production & Industrial Engineering**

**IIT Delhi**