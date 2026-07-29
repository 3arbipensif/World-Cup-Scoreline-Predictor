import pandas as pd

path = "/Users/aminkaabi/Downloads/final_df.csv"
df = pd.read_csv(path)

def make_features(df, target_col):
    X = df[['diff_elo']]
    y = df[target_col].copy()
    return X, y