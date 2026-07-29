import pandas as pd
import statsmodels.api as sm
from src.features.elo_utils import get_latest_elo
from src.models.train_common import train_model
from sklearn.model_selection import train_test_split
from src.features.create_features import make_features
from src.features.elo_utils import build_elo_reference
df = pd.read_csv("/Users/aminkaabi/Downloads/final_df.csv")

#define home features
X, y = make_features(df, "home_score")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
home_output = train_model(X_train, X_test, y_train, y_test)
result = home_output["artifacts"]["result"]
scaler = home_output["artifacts"]["scaler"]

#define away features

X_away, y_away = make_features(df, "away_score")

X_train_away, X_test_away, y_train_away, y_test_away = train_test_split(
    X_away, y_away, test_size=0.2, random_state=42
)

away_output = train_model(X_train_away, X_test_away, y_train_away, y_test_away)

result_away = away_output["artifacts"]["result"]
scaler_away = away_output["artifacts"]["scaler"]


def predict_match(home_team, away_team, eloref, year=None):
    elo_home = get_latest_elo(elo_ref, home_team, year)
    elo_away = get_latest_elo(elo_ref, away_team, year)

    if elo_home is None or elo_away is None:
        return {"error": "Elo introuvable pour une des deux équipes"}

    diff_elo = elo_home - elo_away

    match_df = pd.DataFrame({'diff_elo': [diff_elo]})

    match_scaled_home = scaler.transform(match_df)
    match_scaled_home = pd.DataFrame(match_scaled_home, columns=['diff_elo'])
    match_c_home = sm.add_constant(match_scaled_home, has_constant='add')

    match_scaled_away = scaler_away.transform(match_df)
    match_scaled_away = pd.DataFrame(match_scaled_away, columns=['diff_elo'])
    match_c_away = sm.add_constant(match_scaled_away, has_constant='add')

    pred_home = float(result.predict(match_c_home)[0])
    pred_away = float(result_away.predict(match_c_away)[0])

    return {
        "home_team": home_team,
        "away_team": away_team,
        "elo_home": round(elo_home, 2),
        "elo_away": round(elo_away, 2),
        "diff_elo": round(diff_elo, 2),
        "pred_home_goals": round(pred_home, 2),
        "pred_away_goals": round(pred_away, 2)
    }


def print_prediction(pred):
    if "error" in pred:
        print(pred["error"])
        return

    rows = [
        ("Home team", pred["home_team"]),
        ("Away team", pred["away_team"]),
        ("Elo home", f"{pred['elo_home']:.2f}"),
        ("Elo away", f"{pred['elo_away']:.2f}"),
        ("Diff elo", f"{pred['diff_elo']:.2f}"),
        ("Pred home goals", f"{pred['pred_home_goals']:.2f}"),
        ("Pred away goals", f"{pred['pred_away_goals']:.2f}")
    ]

    left = max(len(r[0]) for r in rows)
    right = max(len(str(r[1])) for r in rows)

    line = f"+-{'-' * left}-+-{'-' * right}-+"

    print(line)
    print(f"| {'Field'.ljust(left)} | {'Value'.ljust(right)} |")
    print(line)

    for field, value in rows:
        print(f"| {field.ljust(left)} | {str(value).ljust(right)} |")

    print(line)

elo_ref = build_elo_reference(df)
prediction = predict_match("Spain", "France", elo_ref, year=2026)
print(print_prediction(prediction))