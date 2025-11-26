from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('rf_model.pkl')

# Extract model columns from training data (these are your one-hot encoded features)
dummy_data = pd.read_csv('donor_recipient_data.csv')
dummy_X = pd.get_dummies(dummy_data.drop('MATCH', axis=1))
MODEL_COLUMNS = dummy_X.columns

@app.route('/match', methods=['POST'])
def match():
    try:
        data = request.json
        df = pd.DataFrame([data])
        df_encoded = pd.get_dummies(df)
        for col in MODEL_COLUMNS:
            if col not in df_encoded:
                df_encoded[col] = 0
        df_encoded = df_encoded[MODEL_COLUMNS]
        prediction = model.predict(df_encoded)
        return jsonify({"match": int(prediction[0])})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(port=5000)
