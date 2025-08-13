from sklearn.metrics import confusion_matrix, classification_report, roc_curve
import pickle
import pandas as pd
import os
os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
from src.model_training import _model_training




# load the model and scaler

with open(r"C:\Users\Priya Bhaskar\OneDrive\Documents\machine_learning_projects\heart_disease_prediction\models\logistic_model.pkl", mode='rb') as f:
    logistic_model = pickle.load(f)

print(logistic_model)

with open(r"C:\Users\Priya Bhaskar\OneDrive\Documents\machine_learning_projects\heart_disease_prediction\models\scaler.pkl", mode='rb') as f:
    scaler = pickle.load(f)


df = pd.read_csv(r"C:\Users\Priya Bhaskar\OneDrive\Documents\machine_learning_projects\heart_disease_prediction\data\processed_data.csv")
# print(df.head())

predictions, y_test = _model_training()
# print(y_test)

def metrics():
    con_matrix = confusion_matrix(y_true=y_test, y_pred=predictions)
    class_report = classification_report(y_true=y_test, y_pred=predictions)
    return con_matrix, class_report


def test_examples():
    

    questions = pd.DataFrame([
        {
            "male": 1,
            "age": 60,
            "cigsPerDay": 20,
            "BPMeds": 1,
            "prevalentStroke": 0,
            "prevalentHyp": 1,
            "diabetes": 1,
            "sysBP": 150,
            "glucose": 130
        },
        {
            "male": 0,
            "age": 45,
            "cigsPerDay": 0,
            "BPMeds": 0,
            "prevalentStroke": 0,
            "prevalentHyp": 0,
            "diabetes": 0,
            "sysBP": 120,
            "glucose": 85
        }
    ])

    X_scaled = scaler.transform(questions)
    examples_pred = logistic_model.predict(X_scaled)
    return examples_pred



if __name__ == "__main__":
    m,r = metrics()
    question_pred = test_examples()
    print(m)
    print(r)
    print(f"Predicted for examples: {question_pred}") # This has returned --->>> Predicted for examples: [1 0]


