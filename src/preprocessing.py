import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler



# load the dataset
df = pd.read_csv('data/framingham.csv')
print(df.head())

    



# def clean_data(dataframe):
#     dataframe_info = dataframe.info()
#     num_report = dataframe.isnull().sum()
#     num_percentage = num_report/len(dataframe) * 100
#     print(f"percentage of the missing values for the columns {num_percentage}")
#     print(dataframe_info)

#     return num_report


if __name__ == "__main__":
    pass
    # df_cleaned = clean_data(dataframe=df)
    # print(df_cleaned)
    

    