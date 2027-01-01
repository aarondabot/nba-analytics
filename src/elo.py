import pandas as pd


def expected_home(r_home, r_away, hfa):
    return 1 / (1 + 10 ** ((r_away - (r_home + hfa)) / 400))


def run_elo(games, k=20, hfa=100, carryover=0.75, base=1500):
    """Run Elo over games (must be sorted by date).
    Returns a copy of games with ELO_PROB (the pre-game home win
    probability) and the final ratings dict."""
    ratings = {}
    last_season = None
    probs = []

    for row in games.itertuples():
        # at the start of a new season, pull ratings toward the mean
        if last_season is not None and row.SEASON != last_season:
            for team in ratings:
                ratings[team] = carryover * ratings[team] + (1 - carryover) * base
        last_season = row.SEASON

        r_home = ratings.get(row.HOME, base)
        r_away = ratings.get(row.AWAY, base)

        p = expected_home(r_home, r_away, hfa)   # predict first...
        probs.append(p)

        delta = k * (row.HOME_WIN - p)            # ...then update
        ratings[row.HOME] = r_home + delta
        ratings[row.AWAY] = r_away - delta

    out = games.copy()
    out["ELO_PROB"] = probs
    return out, ratings