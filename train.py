import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

print("Loading datasets...")

# Load datasets
matches = pd.read_csv("matches (1).csv")
deliveries = pd.read_csv("deliveries (2).csv")
# Keep required columns
matches = matches[['id', 'city', 'winner']]

# Merge datasets
deliveries = deliveries.merge(
    matches,
    left_on='match_id',
    right_on='id'
)

# First innings total score
total_score_df = deliveries.groupby(
    ['match_id', 'inning']
)['total_runs'].sum().reset_index()

total_score_df = total_score_df[
    total_score_df['inning'] == 1
]

total_score_df.rename(
    columns={'total_runs': 'first_innings_score'},
    inplace=True
)

# Merge total score
match_df = deliveries.merge(
    total_score_df,
    on='match_id'
)


# Only second innings
match_df = match_df[
    match_df['inning_x'] == 2
]

# Current score
match_df['current_score'] = (
    match_df.groupby('match_id')
    ['total_runs']
    .cumsum()
)

# Runs left
match_df['runs_left'] = (
    match_df['first_innings_score']
    - match_df['current_score']
)

# Balls left
match_df['balls_left'] = (
    120 -
    (
        match_df['over'] * 6
        + match_df['ball']
    )
)

# Wickets left
match_df['player_dismissed'] = (
    match_df['player_dismissed']
    .fillna("0")
)

match_df['wickets'] = (
    10 -
    match_df.groupby('match_id')
    ['player_dismissed']
    .transform(
        lambda x: (x != "0").cumsum()
    )
)

# Current run rate
match_df['crr'] = (
    match_df['current_score'] * 6
) / (
    120 - match_df['balls_left']
)

# Required run rate
match_df['rrr'] = (
    match_df['runs_left'] * 6
) / match_df['balls_left']

# Result column
match_df['result'] = (
    match_df['winner']
    == match_df['batting_team']
).astype(int)

# Final dataframe
final_df = match_df[
    [
        'batting_team',
        'bowling_team',
        'city',
        'runs_left',
        'balls_left',
        'wickets',
        'first_innings_score',
        'crr',
        'rrr',
        'result'
    ]
]

final_df.dropna(inplace=True)

# Features and target
print("Rows before cleaning:", len(final_df))


final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
final_df.dropna(inplace=True)

print("Rows after cleaning:", len(final_df))
X = final_df.drop('result', axis=1)
y = final_df['result']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Transformer
trf = ColumnTransformer(
    [
        (
            'trf',
            OneHotEncoder(handle_unknown='ignore'),
            ['batting_team', 'bowling_team', 'city']
        )
    ],
    remainder='passthrough'
)

# Pipeline
pipe = Pipeline([
    ('step1', trf),
    ('step2', LogisticRegression(max_iter=1000))
])

print("Training model...")

pipe.fit(X_train, y_train)

# Save model
with open("ipl_model.pkl", "wb") as f:
    pickle.dump(pipe, f)

print("Model saved successfully as ipl_model.pkl")
