"""Honest model evaluation: every number here comes from predictions made before the game.

Two sources:
  - Backtest (data/backtest_predictions.csv): the weekly retrain replayed over past seasons,
    see src/model/backtest.py.
  - Live (data/predictions.csv): predictions logged by the daily job before tip-off.
"""
import math
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, confusion_matrix
from sklearn.calibration import calibration_curve

from src.model.backtest import BACKTEST_PATH

LIVE_PATH = "data/predictions.csv"
PROCESSED_PATH = "data/nba_games_processed.csv"

# Seasons in the headline number. Recent seasons reflect how the current model performs;
# early backtest seasons were predicted by models trained on only ~2 seasons of data.
HEADLINE_SEASONS = 3

# 2020: the bubble restart had small seeding-game slates, so the rule below can't find the
# end of the regular season. Known date.
REGULAR_SEASON_END_OVERRIDES = {2020: pd.Timestamp("2020-08-14")}


def mark_postseason(df):
    """Add `postseason` (play-in + playoffs).

    Rule: the regular season ends on the last day with 8+ games (the final day has all 30
    teams playing); postseason days never have more than 4. Verified against the real end
    dates for 2016-2026. Only dates from April onward can be postseason, so an in-progress
    season is never flagged.
    """
    df = df.copy()
    dates = pd.to_datetime(df["date"])
    per_day = df.groupby([df["season"], dates]).size().rename("n").reset_index()
    per_day.columns = ["season", "date", "n"]
    reg_end = per_day[per_day["n"] >= 8].groupby("season")["date"].max()
    reg_end.update(pd.Series(REGULAR_SEASON_END_OVERRIDES))
    end = df["season"].map(reg_end)
    april_1 = pd.to_datetime(df["season"].astype(str) + "-04-01")
    df["postseason"] = (dates > end) & (dates >= april_1)
    return df


def summarize(df):
    """Score a set of games. Every game counts once (pooled), not averaged per week."""
    y, p = df["actual"], df["home_prob_win"]
    n = len(df)
    acc = accuracy_score(y, (p > 0.5).astype(int))
    return {
        "games": n,
        "accuracy": acc,
        "accuracy_ci95": 1.96 * math.sqrt(acc * (1 - acc) / n),  # +/- this, normal approximation
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        # Baselines: what simple rules would have scored on the same games.
        "baseline_home": y.mean(),  # always pick the home team
        "baseline_elo": accuracy_score(y, (df["home_elo"] > df["away_elo"]).astype(int)),  # pick higher Elo
    }


def load_backtest():
    return mark_postseason(pd.read_csv(BACKTEST_PATH))


def load_live():
    """Scored live predictions, with pre-game Elo attached for the baseline."""
    live = pd.read_csv(LIVE_PATH)
    live = live[live["actual"] != -1].copy()
    elo = pd.read_csv(PROCESSED_PATH, usecols=["id", "season", "home_elo", "away_elo"])
    live = live.merge(elo, on="id", how="inner")
    return live


def headline(backtest):
    seasons = sorted(backtest["season"].unique())[-HEADLINE_SEASONS:]
    recent = backtest[backtest["season"].isin(seasons)]
    return summarize(recent), seasons


def season_table(backtest):
    rows = []
    for season, g in backtest.groupby("season"):
        for label, part in (("Regular season", g[~g["postseason"]]), ("Postseason", g[g["postseason"]])):
            if len(part):
                rows.append({"Season": season, "Phase": label, **summarize(part)})
    return pd.DataFrame(rows)


def confusion_and_calibration(df):
    y, p = df["actual"], df["home_prob_win"]
    cm = confusion_matrix(y, (p > 0.5).astype(int)).tolist()
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
    return cm, prob_true.tolist(), prob_pred.tolist()


def load_and_process_time_series(csv_path=LIVE_PATH):
    df = pd.read_csv(csv_path)

    df = df[df['actual'] != -1].copy()

    if df.empty:
        return None

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    df['predicted_winner'] = (df['home_prob_win'] > 0.5).astype(int)

    dates = []
    cum_accuracies = []
    cum_log_losses = []

    unique_dates = df['date'].dt.date.unique()

    for date in unique_dates:
        history_df = df[df['date'].dt.date <= date]

        acc = accuracy_score(history_df['actual'], history_df['predicted_winner'])

        ll = log_loss(history_df['actual'], history_df['home_prob_win'], labels=[0, 1])

        dates.append(date)
        cum_accuracies.append(acc)
        cum_log_losses.append(ll)

    plot_df = pd.DataFrame({
        'Date': dates,
        'Cumulative Accuracy': cum_accuracies,
        'Cumulative Log Loss': cum_log_losses
    })

    return plot_df
