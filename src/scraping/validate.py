import pandas as pd

# Columns that must always be present and non-null for a game row.
CORE_STATS = ["mp", "fg", "fga", "fg%", "pts", "total", "ortg", "drtg"]

# Plausible ranges for a single team's game totals (inclusive).
# Based on 2016-2026 data with headroom: real games fall well inside these.
RANGES = {
    "mp": (240, 400),      # 48 min * 5 players, more with overtime
    "pts": (40, 200),
    "fg": (10, 90),
    "fga": (40, 150),
    "fg%": (0.15, 0.85),
    "ortg": (40, 200),
    "drtg": (40, 200),
}

# Columns that exist in the CSV but are always empty (dropped in feature engineering).
IGNORED_COLS = {"Unnamed: 0", "gmsc", "+/-", "gmsc_opp", "+/-_opp"}


class DataValidationError(Exception):
    pass


def validate_new_games(new_df, existing_df=None):
    """Raise DataValidationError if newly parsed games look wrong.

    Run before appending to nba_games.csv so bad scrapes never reach the dataset.
    """
    problems = []

    # Schema: new rows must have the same columns as the existing CSV, otherwise
    # concat fills the gaps with NaN and dropna() in feature engineering silently
    # deletes rows.
    if existing_df is not None:
        old_cols = set(existing_df.columns) - IGNORED_COLS
        new_cols = set(new_df.columns) - IGNORED_COLS
        if old_cols - new_cols:
            problems.append(f"missing columns: {sorted(old_cols - new_cols)}")
        if new_cols - old_cols:
            problems.append(f"unexpected new columns: {sorted(new_cols - old_cols)}")

    # Structure: each game is exactly 2 rows, one home and one away.
    sizes = new_df.groupby("id").size()
    bad_ids = sizes[sizes != 2].index.tolist()
    if bad_ids:
        problems.append(f"games without exactly 2 rows: {bad_ids[:10]}")

    home_sums = new_df.groupby("id")["home"].sum()
    bad_home = home_sums[home_sums != 1].index.tolist()
    if bad_home:
        problems.append(f"games without exactly one home team: {bad_home[:10]}")

    dupes = new_df[new_df.duplicated(["id", "team"], keep=False)]
    if not dupes.empty:
        problems.append(f"duplicate (id, team) rows: {dupes['id'].unique().tolist()[:10]}")

    if existing_df is not None:
        overlap = set(new_df["id"]) & set(existing_df["id"])
        if overlap:
            problems.append(f"games already in CSV: {sorted(overlap)[:10]}")

    # Missing values in core stats (read_stats coerces unparseable text to NaN).
    for col in CORE_STATS + [f"{c}_opp" for c in CORE_STATS if c != "total"] + ["total_opp"]:
        if col not in new_df.columns:
            continue  # already reported by the schema check
        n_null = new_df[col].isna().sum()
        if n_null:
            problems.append(f"{n_null} null values in '{col}'")

    # Ranges.
    for col, (lo, hi) in RANGES.items():
        for c in (col, f"{col}_opp"):
            if c not in new_df.columns:
                continue
            out = new_df[(new_df[c] < lo) | (new_df[c] > hi)]
            if not out.empty:
                problems.append(f"'{c}' outside [{lo}, {hi}] in games: {out['id'].unique().tolist()[:10]}")

    # Consistency between box score and line score.
    if {"pts", "total", "pts_opp", "total_opp"} <= set(new_df.columns):
        mismatch = new_df[(new_df["pts"] != new_df["total"]) | (new_df["pts_opp"] != new_df["total_opp"])]
        if not mismatch.empty:
            problems.append(f"box-score pts != line-score total in games: {mismatch['id'].unique().tolist()[:10]}")

        ties = new_df[new_df["total"] == new_df["total_opp"]]
        if not ties.empty:
            problems.append(f"tied final scores (impossible in NBA): {ties['id'].unique().tolist()[:10]}")

        wrong_winner = new_df[new_df["won"] != (new_df["total"] > new_df["total_opp"])]
        if not wrong_winner.empty:
            problems.append(f"'won' inconsistent with scores in games: {wrong_winner['id'].unique().tolist()[:10]}")

    # Both rows of a game must mirror each other.
    if {"team", "team_opp"} <= set(new_df.columns):
        pairs = new_df.merge(
            new_df[["id", "team", "pts"]].rename(columns={"team": "team_opp", "pts": "pts_check"}),
            on=["id", "team_opp"], how="left",
        )
        unmirrored = pairs[pairs["pts_check"] != pairs["pts_opp"]]
        if not unmirrored.empty:
            problems.append(f"home/away rows don't mirror each other in games: {unmirrored['id'].unique().tolist()[:10]}")

    if problems:
        raise DataValidationError(
            f"{len(problems)} problem(s) in {new_df['id'].nunique()} new games:\n  - " + "\n  - ".join(problems)
        )


def validate_combined(df):
    """Final check on the full dataset before it is written."""
    dupes = df[df.duplicated(["id", "team"], keep=False)]
    if not dupes.empty:
        raise DataValidationError(f"duplicate (id, team) rows in combined data: {dupes['id'].unique().tolist()[:10]}")
