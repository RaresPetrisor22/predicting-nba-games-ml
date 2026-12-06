"""Walk-forward backtest: replay the weekly retrain schedule over past seasons.

Production does this:
  - Every Monday the model is retrained on all games played before that Monday.
  - That model predicts every game until the next Monday's retrain. The daily job runs
    before the Monday retrain, so Monday's games are still predicted by the previous model.
    One model therefore covers Tuesday .. following Monday.

The backtest rebuilds every one of those Monday models from history and uses each one only
for its own week, so every game is predicted by a model that has never seen its result.
"""
import pandas as pd
from datetime import timedelta

from src.model.train import make_model, prepare_training_data

BACKTEST_PATH = "data/backtest_predictions.csv"


def retrain_monday(date):
    """The Monday whose model would have predicted a game on `date` in production.

    Tue..Sun -> the Monday just before. Monday -> the previous week's Monday,
    because on Mondays the predictions run before the retrain.
    """
    days_back = date.weekday() or 7  # weekday(): Mon=0 .. Sun=6
    return date - timedelta(days=days_back)


def run_backtest(features, start_season=2018):
    """`features` is the output of build_features(): one row per game, home-team view.

    Features are already point-in-time safe (rolling averages use closed='left', Elo is the
    pre-game rating), so they are built once; only the model fit is redone each week.
    """
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["retrain_monday"] = df["date"].apply(retrain_monday)

    # Drop the helper columns: as datetimes they would not be removed with the other
    # non-numeric columns. Production sees `date` as text, which is dropped.
    X_all, y_all = prepare_training_data(df.drop(columns=["retrain_monday", "date"]))

    results = []
    test_weeks = sorted(df.loc[df["season"] >= start_season, "retrain_monday"].unique())

    for monday in test_weeks:
        train_mask = df["date"] < monday                 # everything played before the retrain
        test_mask = df["retrain_monday"] == monday       # the week this model would serve

        model = make_model()
        model.fit(X_all[train_mask], y_all[train_mask])
        home_prob = model.predict_proba(X_all[test_mask])[:, 1]

        week = df.loc[test_mask, ["id", "date", "season", "team", "team_opp", "home_elo", "away_elo"]].copy()
        week["home_prob_win"] = home_prob
        week["actual"] = y_all[test_mask].values
        week["model_trained_on_games_before"] = monday.date()
        week["training_games"] = int(train_mask.sum())
        results.append(week)

    out = pd.concat(results, ignore_index=True)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out
