import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

data = pd.read_csv('donor_recipient_data.csv')
X = pd.get_dummies(data.drop('MATCH', axis=1))
y = data['MATCH']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
joblib.dump(model, 'rf_model.pkl')
print("Model trained and saved!")
