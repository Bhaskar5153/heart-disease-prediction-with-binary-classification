import os
import json
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))



df = pd.read_csv(r'C:\Users\Priya Bhaskar\OneDrive\Documents\machine_learning_projects\heart_disease_prediction\data\processed_data.csv')

X = df.drop(columns=['TenYearCHD'])
y = df['TenYearCHD']

def model_training():
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    log_regression = LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0.5)
    log_regression.fit(X_train, y_train)
    prediction = log_regression.predict(X_test)

    with open(os.path.join(MODEL_DIR, 'logistic_model.pkl'), mode='wb') as f:
        pickle.dump(log_regression, f)

    with open(os.path.join(MODEL_DIR, 'scaler.pkl'), mode='wb') as f:
        pickle.dump(scaler, f)


    return prediction




if __name__ == "__main__":
    pred = model_training()
    print(pred)


