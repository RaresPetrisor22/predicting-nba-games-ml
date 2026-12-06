import pandas as pd
import pytest

from src.features.feature_engineer import compute_rolling_averages, keep_home_games_only


OTHER_STATS = ['fg', 'fga', 'fg%', '3p', '3pa', '3p%', 'ft', 'fta', 'ft%', 'orb', 'drb', 'trb', 'ast',
               'stl', 'blk', 'tov', 'pf', 'ts%', 'efg%', '3par', 'ftr', 'orb%', 'drb%', 'trb%', 'ast%',
               'stl%', 'blk%', 'tov%', 'usg%', 'ortg', 'drtg']


def two_team_series(n_games=12):
    """A and B play each other n_games times. A scores 100 + i in game i, B scores 95.

    Every other box-score stat is a constant 1.0: only pts is used in the assertions.
    """
    filler = {s: 1.0 for s in OTHER_STATS} | {f"{s}_opp": 1.0 for s in OTHER_STATS}
    rows = []
    for i in range(n_games):
        gid = f"g{i:02d}"
        date = f"2024-01-{i + 1:02d}"
        a_pts, b_pts = 100 + i, 95
        home_a = i % 2
        rows.append({"id": gid, "date": date, "team": "A", "team_opp": "B", "home": home_a, "home_opp": 1 - home_a,
                     "pts": a_pts, "pts_opp": b_pts, "won": 1, "won_opp": 0, **filler})
        rows.append({"id": gid, "date": date, "team": "B", "team_opp": "A", "home": 1 - home_a, "home_opp": home_a,
                     "pts": b_pts, "pts_opp": a_pts, "won": 0, "won_opp": 1, **filler})
    return pd.DataFrame(rows)


def test_rolling_average_uses_only_the_previous_10_games():
    out = compute_rolling_averages(two_team_series())
    a = out[out["team"] == "A"].set_index("id")

    # Game 10 (11th game): average of games 0-9 = 100..109 -> 104.5. Its own 110 is excluded.
    assert a.loc["g10", "pts_roll10"] == pytest.approx(104.5)
    # Game 11: average of games 1-10 = 101..110 -> 105.5
    assert a.loc["g11", "pts_roll10"] == pytest.approx(105.5)
    # Points allowed: B always scored 95
    assert a.loc["g10", "pts_opp_roll10"] == pytest.approx(95)


def test_rolling_average_does_not_change_when_current_result_changes():
    base = two_team_series()
    changed = base.copy()
    changed.loc[(changed["id"] == "g10") & (changed["team"] == "A"), "pts"] = 999

    a1 = compute_rolling_averages(base).set_index(["id", "team"])
    a2 = compute_rolling_averages(changed).set_index(["id", "team"])
    assert a1.loc[("g10", "A"), "pts_roll10"] == a2.loc[("g10", "A"), "pts_roll10"]
    # ...but the next game's average does change
    assert a1.loc[("g11", "A"), "pts_roll10"] != a2.loc[("g11", "A"), "pts_roll10"]


def test_games_without_10_games_of_history_are_dropped():
    out = compute_rolling_averages(two_team_series())
    assert sorted(out["id"].unique()) == ["g10", "g11"]


def test_opponent_history_is_the_opponents_own_rolling_average():
    out = compute_rolling_averages(two_team_series()).set_index(["id", "team"])
    # In A's row, the opponent-history column holds B's own pts_roll10 (B always scored 95).
    assert out.loc[("g10", "A"), "pts_roll10_opp_history"] == pytest.approx(95)
    assert out.loc[("g10", "B"), "pts_roll10_opp_history"] == pytest.approx(104.5)


def test_each_game_kept_once_from_home_perspective():
    out = keep_home_games_only(compute_rolling_averages(two_team_series()))
    assert out["id"].is_unique
    # g10: i=10 -> A is away, so the home team is B. g11: A is home.
    assert out.set_index("id")["team"].to_dict() == {"g10": "B", "g11": "A"}
