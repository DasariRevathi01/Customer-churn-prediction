from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model + encoders
model = joblib.load("model/model.pkl")
encoders = joblib.load("model/encoders.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    tenure = float(request.form["tenure"])
    monthly = float(request.form["MonthlyCharges"])
    total = float(request.form["TotalCharges"])

    contract = encoders["Contract"].transform([request.form["Contract"]])[0]
    internet = encoders["InternetService"].transform([request.form["InternetService"]])[0]
    payment = encoders["PaymentMethod"].transform([request.form["PaymentMethod"]])[0]

    features = np.array([[tenure, monthly, total, contract, internet, payment]])

    prediction = model.predict(features)[0]

    result = "⚠️ Customer will churn" if prediction == 1 else "✅ Customer will stay"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    print("Starting Flask app...")
    app.run(debug=True)