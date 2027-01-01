import numpy as np
import pandas as pd


def build_features(results):
    """results: games table with ELO_PROB, sorted by date."""
    g = results.reset_index(drop=True).copy()
    g["GAME_IDX"] = g.index

    home = pd.DataFrame({"GAME_IDX": g.GAME_IDX, "TEAM": g.HOME, "DATE": g.GAME_DATE,
                         "MARGIN": g.HOME_PTS - g.AWAY_PTS, "SIDE": "HOME"})
    away = pd.DataFrame({"GAME_IDX": g.GAME_IDX, "TEAM": g.AWAY, "DATE": g.GAME_DATE,
                         "MARGIN": g.AWAY_PTS - g.HOME_PTS, "SIDE": "AWAY"})

    long = pd.concat([home, away]).sort_values(["TEAM", "DATE", "GAME_IDX"])
    grp = long.groupby("TEAM")
    # shift(1) so a game's own result never feeds its own features
    long["FORM"] = grp["MARGIN"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    long["REST"] = grp["DATE"].diff().dt.days.clip(upper=7).fillna(3)

    h = long[long.SIDE == "HOME"].set_index("GAME_IDX")[["FORM", "REST"]].add_prefix("HOME_")
    a = long[long.SIDE == "AWAY"].set_index("GAME_IDX")[["FORM", "REST"]].add_prefix("AWAY_")
    g = g.join(h, on="GAME_IDX").join(a, on="GAME_IDX")

    g["FORM_DIFF"] = g["HOME_FORM"] - g["AWAY_FORM"]
    g["REST_DIFF"] = g["HOME_REST"] - g["AWAY_REST"]
    g["ELO_LOGIT"] = np.log(g["ELO_PROB"] / (1 - g["ELO_PROB"]))
    return g