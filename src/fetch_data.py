import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]

frames = []
for season in SEASONS:
    print(f"Fetching {season}...")
    games = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
        timeout=60,
    ).get_data_frames()[0]
    games["SEASON"] = season
    frames.append(games)
    time.sleep(2)  # be polite to the NBA servers

df = pd.concat(frames, ignore_index=True)
df.to_parquet("data/games_raw.parquet")
print(df.shape)
print(df.head())