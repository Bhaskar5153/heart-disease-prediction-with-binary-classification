from imblearn.over_sampling import SMOTE
import pandas as pd
from sklearn.model_selection import train_test_split

dataframe = pd.read_csv(r"C:\Users\Priya Bhaskar\OneDrive\Documents\machine_learning_projects\heart_disease_prediction\data\processed_data.csv")


def apply_smote(df, target="TenYearCHD", test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    return X_train_resampled, X_test, y_train_resampled, y_test

if __name__ == "__main__":
    print(apply_smote(df=dataframe))

