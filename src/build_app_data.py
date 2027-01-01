import pandas as pd
from elo import run_elo

K, HFA, CARRY = 15, 50, 0.7

games = pd.read_parquet("data/games_clean.parquet")
results, final_ratings = run_elo(games, k=K, hfa=HFA, carryover=CARRY, use_mov=True)

cols = ["GAME_DATE", "SEASON", "HOME", "AWAY", "HOME_PTS", "AWAY_PTS",
        "HOME_WIN", "ELO_PROB", "HOME_ELO", "AWAY_ELO"]
results[cols].to_parquet("data/app_games.parquet")

ratings = pd.Series(final_ratings, name="RATING").rename_axis("TEAM").reset_index()
ratings.to_parquet("data/ratings_final.parquet")
print(ratings.sort_values("RATING", ascending=False).head())