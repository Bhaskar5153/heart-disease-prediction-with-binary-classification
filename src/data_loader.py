import os
import logging
import pandas as pd
import kaggle
# from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi

from src.config import KAGGLE_DATA_SLUG, FILE_NAME, ROOT_DIR, DATA_DIR


def load_dataset():
    api = KaggleApi()
    api.authenticate()

    # download the dataset from kaggle using api
    api.dataset_download_files(dataset=KAGGLE_DATA_SLUG, path=DATA_DIR, unzip=True)

    # load the CSV file in pandas
    csv_filepath = os.path.join(DATA_DIR, FILE_NAME)
    # if not csv_filepath:
    #     logging.INFO(f"File not found for {csv_filepath}")
    
    df = pd.read_csv(csv_filepath)
    return df



if __name__ == "__main__":
    df = load_dataset()
    print(df.head())
        



