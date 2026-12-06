from datetime import date

import numpy as np
import pandas as pd
import pytest

import src.model.backtest as backtest
from src.model.backtest import retrain_monday, run_backtest


# --- which Monday's model predicts which game ------------------------------------------

@pytest.mark.parametrize("game_day, expected_monday", [
    (date(2026, 12, 1), date(2026, 11, 30)),   # Tue -> the day before
    (date(2026, 12, 6), date(2026, 11, 30)),   # Sun -> same week's Monday
    (date(2026, 12, 7), date(2026, 11, 30)),   # Mon -> PREVIOUS Monday (predictions run before the retrain)
    (date(2026, 12, 8), date(2026, 12, 7)),    # Tue -> new week's model
])
def test_retrain_monday(game_day, expected_monday):
    assert retrain_monday(game_day) == expected_monday


# --- the walk-forward loop ---------------------------------------------------------------

def synthetic_features(seed=0):
    """Feature table shaped like build_features() output: 2 seasons, 3 games a day."""
    rng = np.random.default_rng(seed)
    dates = [d for d in pd.date_range("2016-10-25", "2018-04-10") if d.month not in (7, 8, 9)]
    rows = []
    for d in dates:
        for g in range(3):
            x = rng.normal()
            rows.append({
                "id": f"{d:%Y%m%d}{g}", "date": d.strftime("%Y-%m-%d"),
                "season": 2017 if d < pd.Timestamp("2017-07-01") else 2018,
                "team": "H", "team_opp": "A", "x": x,
                "home_elo": 1500 + 50 * x, "away_elo": 1500,
                "target": int(x + rng.normal() > 0),
                # columns prepare_training_data drops
                "pts": 0, "pts_opp": 0, "won": 0, "mp": 0,
                "usg%_roll10": 0, "usg%_opp_roll10": 0, "usg%_roll10_opp_history": 0,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def features():
    return synthetic_features()


@pytest.fixture(scope="module")
def result(features):
    return run_backtest(features, start_season=2018)


def test_every_test_game_predicted_exactly_once(result, features):
    expected = set(features.loc[features["season"] >= 2018, "id"])
    assert result["id"].is_unique
    assert set(result["id"]) == expected


def test_every_prediction_comes_from_an_earlier_monday(result):
    game = pd.to_datetime(result["date"])
    monday = pd.to_datetime(result["model_trained_on_games_before"])
    assert (monday.dt.weekday == 0).all()
    assert ((game - monday).dt.days.between(1, 7)).all()


def test_models_never_train_on_games_from_their_monday_or_later(features, monkeypatch):
    """Spy on every fit: the training set must be exactly the games before that Monday."""
    seen_sizes = []
    real_make_model = backtest.make_model

    class Spy:
        def __init__(self):
            self.model = real_make_model()
        def fit(self, X, y):
            seen_sizes.append(len(X))
            self.model.fit(X, y)
            return self
        def predict_proba(self, X):
            return self.model.predict_proba(X)

    monkeypatch.setattr(backtest, "make_model", Spy)
    result = run_backtest(features, start_season=2018)

    dates = pd.to_datetime(features["date"])
    mondays = sorted(pd.to_datetime(result["model_trained_on_games_before"]).unique())
    expected_sizes = [int((dates < m).sum()) for m in mondays]
    assert seen_sizes == expected_sizes


def test_training_window_grows_each_week(result):
    sizes = result.groupby("model_trained_on_games_before")["training_games"].first()
    assert sizes.is_monotonic_increasing


def test_probabilities_are_valid_and_learn_the_signal(result):
    p = result["home_prob_win"]
    assert p.between(0, 1).all()
    # x drives the target, so honest predictions should still beat a coin flip clearly.
    assert ((p > 0.5).astype(int) == result["actual"]).mean() > 0.65
