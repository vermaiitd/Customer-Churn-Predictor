from flask import Flask, render_template, request
import joblib
import pandas as pd


app = Flask(__name__)

# Load model and encoders
model = joblib.load("model/churn_model.pkl")
encoders = joblib.load("model/encoders.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "gender": request.form["gender"],
        "SeniorCitizen": int(request.form["SeniorCitizen"]),
        "Partner": request.form["Partner"],
        "Dependents": request.form["Dependents"],
        "tenure": int(request.form["tenure"]),
        "PhoneService": request.form["PhoneService"],
        "MultipleLines": request.form["MultipleLines"],
        "InternetService": request.form["InternetService"],
        "OnlineSecurity": request.form["OnlineSecurity"],
        "OnlineBackup": request.form["OnlineBackup"],
        "DeviceProtection": request.form["DeviceProtection"],
        "TechSupport": request.form["TechSupport"],
        "StreamingTV": request.form["StreamingTV"],
        "StreamingMovies": request.form["StreamingMovies"],
        "Contract": request.form["Contract"],
        "PaperlessBilling": request.form["PaperlessBilling"],
        "PaymentMethod": request.form["PaymentMethod"],
        "MonthlyCharges": float(request.form["MonthlyCharges"]),
        "TotalCharges": float(request.form["TotalCharges"])
    }

    df = pd.DataFrame([data])

    # Encode categorical columns
    for col in encoders:
        if col in df.columns:
            df[col] = encoders[col].transform(df[col].astype(str))

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    if prediction == 1:
        result = "⚠️ Customer Will Churn"
        confidence = round(probability[1] * 100, 2)
    else:
        result = "✅ Customer Will Stay"
        confidence = round(probability[0] * 100, 2)

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)