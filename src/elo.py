import pandas as pd


def expected_home(r_home, r_away, hfa):
    return 1 / (1 + 10 ** ((r_away - (r_home + hfa)) / 400))


def run_elo(games, k=20, hfa=100, carryover=0.75, base=1500, use_mov=False):
    ratings = {}
    last_season = None
    probs, home_elo, away_elo = [], [], []

    for row in games.itertuples():
        if last_season is not None and row.SEASON != last_season:
            for team in ratings:
                ratings[team] = carryover * ratings[team] + (1 - carryover) * base
        last_season = row.SEASON

        r_home = ratings.get(row.HOME, base)
        r_away = ratings.get(row.AWAY, base)
        home_elo.append(r_home)
        away_elo.append(r_away)

        p = expected_home(r_home, r_away, hfa)
        probs.append(p)

        mult = 1.0
        if use_mov:
            margin = abs(row.HOME_PTS - row.AWAY_PTS)
            if row.HOME_WIN == 1:
                diff = r_home + hfa - r_away
            else:
                diff = r_away - r_home - hfa
            mult = (margin + 3) ** 0.8 / (7.5 + 0.006 * diff)

        delta = k * mult * (row.HOME_WIN - p)
        ratings[row.HOME] = r_home + delta
        ratings[row.AWAY] = r_away - delta

    out = games.copy()
    out["ELO_PROB"] = probs
    out["HOME_ELO"] = home_elo
    out["AWAY_ELO"] = away_elo
    return out, ratings