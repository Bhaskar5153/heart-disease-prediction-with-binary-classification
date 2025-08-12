import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# print(ROOT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
# print(DATA_DIR)
KAGGLE_DATA_SLUG="dileep070/heart-disease-prediction-using-logistic-regression"
FILE_NAME = "framingham.csv"