import pandas as pd

# =========================
# 1) LOAD
# =========================
path2 = "/Users/aminkaabi/Downloads/archive-2/elo_ratings_wc2026.csv"
path3 = "/Users/aminkaabi/Downloads/international_results-master/results.csv"
path4 = "/Users/aminkaabi/Downloads/international_results-master/goalscorers.csv"
path5 = "/Users/aminkaabi/Downloads/international_results-master/former_names.csv"

dg = pd.read_csv(path2)       # elo
dh = pd.read_csv(path3)       # results
di = pd.read_csv(path4)       # goalscorers
names_df = pd.read_csv(path5) # anciens noms

# =========================
# 2) DATES
# =========================
dh['date'] = pd.to_datetime(dh['date'])
di['date'] = pd.to_datetime(di['date'])
names_df['start_date'] = pd.to_datetime(names_df['start_date'])
names_df['end_date'] = pd.to_datetime(names_df['end_date'])

# =========================
# 3) MATCH KEY
# =========================
dh['match_key'] = (
    dh['date'].dt.strftime('%Y-%m-%d') + '|' +
    dh['home_team'].astype(str) + '|' +
    dh['away_team'].astype(str)
)

di['match_key'] = (
    di['date'].dt.strftime('%Y-%m-%d') + '|' +
    di['home_team'].astype(str) + '|' +
    di['away_team'].astype(str)
)

# =========================
# 4) KEEP COMMON MATCHES
# =========================
common_matches = pd.DataFrame({
    'match_key': sorted(set(dh['match_key']).intersection(set(di['match_key'])))
})

dh = dh.merge(common_matches, on='match_key', how='inner')
di = di.merge(common_matches, on='match_key', how='inner')

# =========================
# 5) AGGREGATE GOALSCORERS
# =========================
goals_agg = di.groupby('match_key').agg(
    scorers_count=('scorer', 'count'),
    own_goals_count=('own_goal', 'sum'),
    penalties_count=('penalty', 'sum')
).reset_index()

# =========================
# 6) BUILD FINAL DF
# =========================
final_df = dh.merge(goals_agg, on='match_key', how='left')

# =========================
# 7) STANDARDIZE HISTORICAL NAMES
# =========================
def normalize_team_name(team_name, match_date, names_df):
    match = names_df[
        (names_df['former'] == team_name) &
        (names_df['start_date'] <= match_date) &
        (names_df['end_date'] >= match_date)
    ]
    if not match.empty:
        return match.iloc[0]['current']
    return team_name

final_df['home_team_std'] = final_df.apply(
    lambda row: normalize_team_name(row['home_team'], row['date'], names_df),
    axis=1
)

final_df['away_team_std'] = final_df.apply(
    lambda row: normalize_team_name(row['away_team'], row['date'], names_df),
    axis=1
)

# =========================
# 8) YEAR FOR ELO MERGE
# =========================
final_df['year'] = final_df['date'].dt.year

# =========================
# 9) ELO MERGE
# =========================
elo_home = dg[['year', 'country', 'rating']].rename(columns={
    'country': 'home_team_std',
    'rating': 'elo_home'
})

elo_away = dg[['year', 'country', 'rating']].rename(columns={
    'country': 'away_team_std',
    'rating': 'elo_away'
})

final_df = final_df.merge(elo_home, on=['year', 'home_team_std'], how='left')
final_df = final_df.merge(elo_away, on=['year', 'away_team_std'], how='left')

final_df['diff_elo'] = final_df['elo_home'] - final_df['elo_away']

# =========================
# 10) DISPLAY CHECKS
# =========================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

problems = final_df[final_df['elo_home'].isna() | final_df['elo_away'].isna()].copy()

dg = dg.sort_values(['country', 'year']).copy()
final_df = final_df.sort_values('year').copy()

def latest_rating(team, year):
    rows = dg[(dg['country'] == team) & (dg['year'] <= year)]
    if rows.empty:
        return pd.NA
    return rows.iloc[-1]['rating']

final_df['elo_home'] = final_df.apply(lambda r: latest_rating(r['home_team_std'], r['year']), axis=1)
final_df['elo_away'] = final_df.apply(lambda r: latest_rating(r['away_team_std'], r['year']), axis=1)
final_df['diff_elo'] = final_df['elo_home'] - final_df['elo_away']

final_df = final_df.dropna(subset=['elo_home', 'elo_away', 'diff_elo']).copy()
final_df = final_df.dropna(subset=['elo_home', 'elo_away']).copy()
final_df['diff_elo'] = final_df['elo_home'] - final_df['elo_away']


#final_df.to_csv("/Users/aminkaabi/Downloads/final_df.csv", index=False)

print(final_df.columns.tolist())
print(final_df['tournament'].value_counts().head(30))
print(final_df['tournament'].unique())
