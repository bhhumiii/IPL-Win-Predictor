import streamlit as st
import pandas as pd
import pickle
st.image("IPL-Logo.png", width=200)
st.title("🏏 IPL Winning Team Predictor")
# Load Model
pipe = pickle.load(open("ipl_model.pkl", "rb"))


teams = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Delhi Capitals",
    "Punjab Kings",
    "Rajasthan Royals",
    "Sunrisers Hyderabad"
]

cities = [
    "Mumbai",
    "Delhi",
    "Chennai",
    "Kolkata",
    "Bangalore"
]

batting_team = st.selectbox(
    "Batting Team",
    teams
)

bowling_team = st.selectbox(
    "Bowling Team",
    teams
)

city = st.selectbox(
    "City",
    cities
)

target = st.number_input(
    "Target Score",
    min_value=1
)

score = st.number_input(
    "Current Score",
    min_value=0
)

overs = st.number_input(
    "Overs Completed",
    min_value=0.1,
    max_value=20.0
)

wickets = st.number_input(
    "Wickets Lost",
    min_value=0,
    max_value=10
)

if st.button("Predict"):

    runs_left = target - score

    balls_left = 120 - int(overs * 6)

    wickets_left = 10 - wickets

    crr = score / overs

    rrr = (runs_left * 6) / balls_left

    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets_left],
        'first_innings_score': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    result = pipe.predict_proba(input_df)

    loss = result[0][0]
    win = result[0][1]

    st.subheader("Prediction")

    st.success(
        f"Winning Probability : {round(win*100, 2)}%"
    )

    st.error(
        f"Losing Probability : {round(loss*100, 2)}%"
    )

    if win > loss:
        st.success(f"🏆 Predicted Winner: {batting_team}")
    else:
        st.success(f"🏆 Predicted Winner: {bowling_team}")
