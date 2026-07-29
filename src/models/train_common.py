from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import statsmodels.api as sm
import pandas as pd
from src.features.create_features import make_features

df = pd.read_csv("/Users/aminkaabi/Downloads/final_df.csv")

train_df = df[df['tournament'].str.contains('FIFA World Cup qualification', case=False, na=False)].copy()


def train_model(X_train, X_test, y_train, y_test):
    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train[['diff_elo']] = scaler.fit_transform(X_train[['diff_elo']])
    X_test[['diff_elo']] = scaler.transform(X_test[['diff_elo']])

    X_train_c = sm.add_constant(X_train, has_constant='add')
    X_test_c = sm.add_constant(X_test, has_constant='add')

    model = sm.Poisson(y_train, X_train_c)
    result = model.fit(disp=False)

    train_pred = result.predict(X_train_c)
    test_pred = result.predict(X_test_c)

    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)

    return {
        "artifacts": {
            "result": result,
            "scaler": scaler,
            "features": ["diff_elo"]
        },
        "metrics": {
            "train_mae": round(train_mae, 4),
            "test_mae": round(test_mae, 4)
        },
        "model_info": {
            "params": result.params.round(4).to_dict()
        }
    }

