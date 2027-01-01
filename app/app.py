from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data"
HFA = 50

st.set_page_config(page_title="NBA Elo Ratings", layout="wide")


@st.cache_data
def load():
    games = pd.read_parquet(DATA / "app_games.parquet")
    ratings = pd.read_parquet(DATA / "ratings_final.parquet")
    return games, ratings


games, ratings = load()
teams = sorted(ratings["TEAM"])
rating = dict(zip(ratings["TEAM"], ratings["RATING"]))

st.title("NBA Elo Ratings and Game Predictions")
st.caption("Elo with margin of victory, built from the 2021-22 through 2024-25 regular seasons.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Current ratings", "Rating history", "Matchup predictor", "Model results"]
)

with tab1:
    r = ratings.sort_values("RATING")
    fig = px.bar(r, x="RATING", y="TEAM", orientation="h", height=700)
    fig.update_xaxes(range=[r["RATING"].min() - 50, r["RATING"].max() + 50])
    st.plotly_chart(fig)

with tab2:
    picked = st.multiselect("Teams", teams, default=["BOS", "OKC"])
    home = games[["GAME_DATE", "HOME", "HOME_ELO"]].set_axis(["DATE", "TEAM", "RATING"], axis=1)
    away = games[["GAME_DATE", "AWAY", "AWAY_ELO"]].set_axis(["DATE", "TEAM", "RATING"], axis=1)
    hist = pd.concat([home, away])
    hist = hist[hist["TEAM"].isin(picked)].sort_values("DATE")
    st.plotly_chart(px.line(hist, x="DATE", y="RATING", color="TEAM"))

with tab3:
    c1, c2 = st.columns(2)
    home_t = c1.selectbox("Home team", teams, index=teams.index("BOS"))
    away_t = c2.selectbox("Away team", teams, index=teams.index("LAL"))
    if home_t == away_t:
        st.warning("Pick two different teams.")
    else:
        p = 1 / (1 + 10 ** ((rating[away_t] - (rating[home_t] + HFA)) / 400))
        m1, m2 = st.columns(2)
        m1.metric(f"{home_t} (home) win probability", f"{p:.1%}")
        m2.metric(f"{away_t} win probability", f"{1 - p:.1%}")
        st.caption("Uses ratings as of the end of 2024-25 and a 50-point home-court bonus.")

with tab4:
    st.write("Held-out 2024-25 season (1,225 games). Hyperparameters were chosen on 2022-23 and 2023-24.")
    st.dataframe(pd.DataFrame({
        "Model": ["Home team always wins", "Elo, default settings", "Elo, tuned",
                  "Elo + margin of victory", "Logistic regression (Elo + form + rest)"],
        "Accuracy": ["54.4%", "63.8%", "65.9%", "66.1%", "66.7%"],
        "Log loss": [0.690, 0.629, 0.615, 0.610, 0.606],
    }), hide_index=True)
    st.write("Adding recent form and rest days to Elo improved results by less than the season-to-season noise.")