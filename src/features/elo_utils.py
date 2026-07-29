import pandas as pd

path = "/Users/aminkaabi/Downloads/final_df.csv"
df = pd.read_csv(path)
# create elo dataset
def build_elo_reference(df):
    home_elo = df[['home_team_std', 'year', 'elo_home']].dropna().copy()
    home_elo.columns = ['team', 'year', 'elo']

    away_elo = df[['away_team_std', 'year', 'elo_away']].dropna().copy()
    away_elo.columns = ['team', 'year', 'elo']

    elo_ref = pd.concat([home_elo, away_elo], ignore_index=True)
    elo_ref = (
        elo_ref
        .sort_values(['team', 'year'])
        .drop_duplicates(subset=['team', 'year'], keep='last')
    )


    return elo_ref

elo_ref = build_elo_reference(df)
elo_ref.to_csv("/Users/aminkaabi/Downloads/elo_ref.csv", index=False)



def get_latest_elo(elo_ref, team, year=None):
    team_rows = elo_ref[elo_ref["team"] == team].sort_values("year")
    if year is not None:
        team_rows = team_rows[team_rows["year"] <= year]
    if team_rows.empty:
        return None
    return team_rows.iloc[-1]["elo"]


#resultuts presentation
def print_match_prediction_table(prediction):
    if "error" in prediction:
        print(f"Erreur : {prediction['error']}")
        return

    rows = [
        ("Home team", prediction["home_team"]),
        ("Away team", prediction["away_team"]),
        ("Elo home", f"{prediction['elo_home']:.2f}"),
        ("Elo away", f"{prediction['elo_away']:.2f}"),
        ("Diff elo", f"{prediction['diff_elo']:.2f}"),
        ("Pred home goals", f"{prediction['pred_home_goals']:.2f}"),
        ("Pred away goals", f"{prediction['pred_away_goals']:.2f}")
    ]

    col1_width = max(len(r[0]) for r in rows)
    col2_width = max(len(str(r[1])) for r in rows)

    line = f"+-{'-' * col1_width}-+-{'-' * col2_width}-+"
    print(line)
    print(f"| {'Field'.ljust(col1_width)} | {'Value'.ljust(col2_width)} |")
    print(line)

    for field, value in rows:
        print(f"| {field.ljust(col1_width)} | {str(value).ljust(col2_width)} |")

    print(line)
