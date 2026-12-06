import pandas as pd
import pytest

from src.features.feature_engineer import calculate_elo, compute_elo_feature


# --- the Elo update formula -------------------------------------------------------------

def test_equal_teams_home_wins_by_10_matches_hand_calculation():
    # E = 0.5, K = 20 * (10 + 3)^0.8 / 7.5 = 20.755, change = K * (1 - 0.5) = 10.378
    home, away = calculate_elo(1500, 1500, 110, 100, target=1)
    assert home == pytest.approx(1510.3775, abs=1e-3)
    assert away == pytest.approx(1489.6225, abs=1e-3)


def test_rating_points_are_conserved():
    home, away = calculate_elo(1620, 1480, 98, 105, target=0)
    assert home + away == pytest.approx(1620 + 1480)


def test_winner_gains_and_loser_loses():
    home, away = calculate_elo(1500, 1500, 90, 100, target=0)
    assert home < 1500 < away


def test_upset_moves_ratings_more_than_expected_win():
    # Same margin; the strong team winning is expected, the weak team winning is an upset.
    strong_wins, _ = calculate_elo(1700, 1400, 110, 100, target=1)
    weak_wins, _ = calculate_elo(1400, 1700, 110, 100, target=1)
    assert (weak_wins - 1400) > (strong_wins - 1700)


def test_bigger_margin_means_bigger_change():
    close, _ = calculate_elo(1500, 1500, 101, 100, target=1)
    blowout, _ = calculate_elo(1500, 1500, 130, 100, target=1)
    assert blowout - 1500 > close - 1500 > 0


# --- Elo as a feature over a run of games ----------------------------------------------

def games(rows):
    """rows: (season, home, away, home_pts, away_pts)"""
    df = pd.DataFrame(rows, columns=["season", "team", "team_opp", "pts", "pts_opp"])
    df["target"] = (df["pts"] > df["pts_opp"]).astype(int)
    return df


def test_elo_feature_tracks_a_run_of_games():
    df = compute_elo_feature(games([
        (2020, "A", "B", 110, 100),   # A beats B by 10 at home
        (2020, "B", "A", 100, 110),   # A beats B again, away
        (2020, "A", "C", 100, 90),    # C's first game
    ]))
    # Game 1: everyone starts at 1500.
    assert (df.loc[0, "home_elo"], df.loc[0, "away_elo"]) == (1500, 1500)
    # Game 2: ratings after game 1, the hand-calculated values above.
    assert df.loc[1, "home_elo"] == pytest.approx(1489.6225, abs=1e-3)   # B
    assert df.loc[1, "away_elo"] == pytest.approx(1510.3775, abs=1e-3)   # A
    # Game 3: A has won twice so is above 1510; C is new so starts at 1500.
    assert df.loc[2, "home_elo"] > 1510.3775
    assert df.loc[2, "away_elo"] == 1500


def test_elo_is_the_pre_game_rating_no_leakage():
    # Flipping a game's result must not change that game's own Elo feature,
    # only the ratings in later games.
    base = games([(2020, "A", "B", 110, 100), (2020, "A", "B", 110, 100), (2020, "A", "B", 110, 100)])
    flipped = base.copy()
    flipped.loc[1, ["pts", "pts_opp", "target"]] = [100, 110, 0]

    a, b = compute_elo_feature(base), compute_elo_feature(flipped)
    assert a.loc[1, "home_elo"] == b.loc[1, "home_elo"]
    assert a.loc[1, "away_elo"] == b.loc[1, "away_elo"]
    assert a.loc[2, "home_elo"] != b.loc[2, "home_elo"]


def test_ratings_regress_toward_mean_at_new_season():
    df = compute_elo_feature(games([
        (2020, "A", "B", 110, 100),
        (2021, "A", "B", 110, 100),
    ]))
    # New season: rating = 0.75 * old + 0.25 * 1505
    assert df.loc[1, "home_elo"] == pytest.approx(0.75 * 1510.3775 + 0.25 * 1505, abs=1e-3)
    assert df.loc[1, "away_elo"] == pytest.approx(0.75 * 1489.6225 + 0.25 * 1505, abs=1e-3)
