from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Read values from HTML form
        buying = request.form['buying']
        maint = request.form['maint']
        doors = request.form['doors']
        persons = request.form['persons']
        lug_boot = request.form['lug_boot']
        safety = request.form['safety']

        # Encode using saved encoders
        input_data = np.array([
            encoders['buying'].transform([buying])[0],
            encoders['maint'].transform([maint])[0],
            encoders['doors'].transform([doors])[0],
            encoders['persons'].transform([persons])[0],
            encoders['lug_boot'].transform([lug_boot])[0],
            encoders['safety'].transform([safety])[0]
        ]).reshape(1, -1)

        prediction = model.predict(input_data)[0]
        result = encoders['class'].inverse_transform([prediction])[0]

        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
