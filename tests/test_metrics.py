import math

import pandas as pd
import pytest

from src.model.model_metrics import summarize, mark_postseason


def predictions(n_right, n_wrong, home_elo_higher=True):
    """Home team always won; the model gives 0.7 to n_right games and 0.3 to n_wrong."""
    n = n_right + n_wrong
    return pd.DataFrame({
        "actual": [1] * n,
        "home_prob_win": [0.7] * n_right + [0.3] * n_wrong,
        "home_elo": [1600 if home_elo_higher else 1400] * n,
        "away_elo": [1500] * n,
    })


def test_accuracy_is_pooled_over_games_not_averaged_over_weeks():
    # Week A: 34/50 right. Week B: 1/4 right. Pooled = 35/54, mean of weeks would be 46.5%.
    week_a = predictions(34, 16)
    week_b = predictions(1, 3)
    s = summarize(pd.concat([week_a, week_b]))
    assert s["games"] == 54
    assert s["accuracy"] == pytest.approx(35 / 54)


def test_confidence_interval_formula():
    s = summarize(predictions(70, 30))
    assert s["accuracy_ci95"] == pytest.approx(1.96 * math.sqrt(0.7 * 0.3 / 100))


def test_log_loss_and_brier_hand_values():
    s = summarize(predictions(1, 0))        # one game, p = 0.7, home won
    assert s["log_loss"] == pytest.approx(-math.log(0.7))
    assert s["brier"] == pytest.approx(0.3 ** 2)


def test_baselines():
    s = summarize(predictions(5, 5, home_elo_higher=True))
    assert s["baseline_home"] == 1.0         # home always won
    assert s["baseline_elo"] == 1.0          # higher Elo was home, so also always right
    s = summarize(predictions(5, 5, home_elo_higher=False))
    assert s["baseline_elo"] == 0.0


def schedule(season, days):
    """days: list of (date, n_games)."""
    rows = [{"season": season, "date": d} for d, n in days for _ in range(n)]
    return pd.DataFrame(rows)


def test_postseason_starts_after_last_full_slate():
    df = mark_postseason(schedule(2024, [
        ("2024-04-12", 9), ("2024-04-14", 15),   # last regular-season day: all 30 teams
        ("2024-04-16", 2),                        # play-in
        ("2024-04-20", 4),                        # playoffs
    ]))
    flags = df.groupby("date")["postseason"].first().to_dict()
    assert flags == {"2024-04-12": False, "2024-04-14": False, "2024-04-16": True, "2024-04-20": True}


def test_in_progress_season_is_never_postseason():
    # A December day after the last big slate must not be flagged.
    df = mark_postseason(schedule(2027, [("2026-12-02", 10), ("2026-12-04", 3)]))
    assert not df["postseason"].any()


def test_2020_bubble_override():
    df = mark_postseason(schedule(2020, [
        ("2020-03-10", 10),                       # last big slate before the shutdown
        ("2020-08-14", 6),                        # last seeding game day (regular season)
        ("2020-08-15", 1),                        # play-in
    ]))
    flags = df.groupby("date")["postseason"].first().to_dict()
    assert flags == {"2020-03-10": False, "2020-08-14": False, "2020-08-15": True}
