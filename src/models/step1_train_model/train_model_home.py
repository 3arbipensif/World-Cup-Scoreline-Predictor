from sklearn.model_selection import train_test_split
import pandas as pd
from src.features.create_features import make_features
from src.models.train_common import train_model
from pprint import pprint

df = pd.read_csv("/Users/aminkaabi/Downloads/final_df.csv")
X, y = make_features(df, target_col='home_score')

train_df = df[df['tournament'].str.contains('FIFA World Cup qualification', case=False, na=False)].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

output = train_model(X_train, X_test, y_train, y_test)

display_output = {
    "features": output["artifacts"]["features"],
    "train_mae": output["metrics"]["train_mae"],
    "test_mae": output["metrics"]["test_mae"],
    "params": output["model_info"]["params"]
}

pprint(display_output)

