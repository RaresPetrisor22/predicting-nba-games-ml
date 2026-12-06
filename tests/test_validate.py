import pandas as pd
import pytest

from src.scraping.validate import validate_new_games, validate_combined, DataValidationError


def make_game(gid, home, away, home_pts, away_pts):
    """Two mirrored rows for one game, with the columns the validator checks."""
    def side(team, opp, pts, opp_pts, is_home):
        stats = {"mp": 240.0, "fg": 40.0, "fga": 85.0, "fg%": 0.47, "ortg": 110.0, "drtg": 108.0}
        row = {"id": gid, "team": team, "team_opp": opp, "home": is_home,
               "pts": float(pts), "total": pts, "pts_opp": float(opp_pts), "total_opp": opp_pts,
               "won": pts > opp_pts}
        row.update(stats)
        row.update({f"{k}_opp": v for k, v in stats.items()})
        return row
    return [side(home, away, home_pts, away_pts, 1), side(away, home, away_pts, home_pts, 0)]


@pytest.fixture
def existing():
    return pd.DataFrame(make_game("old1", "BOS", "NYK", 110, 102))


@pytest.fixture
def new():
    return pd.DataFrame(make_game("g1", "LAL", "GSW", 115, 108) + make_game("g2", "MIA", "CHI", 99, 104))


def test_clean_games_pass(new, existing):
    validate_new_games(new, existing)
    validate_combined(pd.concat([existing, new]))


def first(df, col, value):
    df.loc[df.index[0], col] = value
    return df


CORRUPTIONS = {
    "null stat":               (lambda d: first(d, "pts", None), "null values in 'pts'"),
    "game with one row":       (lambda d: d.iloc[1:], "exactly 2 rows"),
    "duplicate rows":          (lambda d: pd.concat([d, d.iloc[:2]]), "exactly 2 rows"),
    "two home teams":          (lambda d: d.assign(home=1), "one home team"),
    "out of range":            (lambda d: first(d, "fg%", 6.5), "'fg%' outside"),
    "box vs line score":       (lambda d: first(d, "total", 999), "pts != line-score total"),
    "tie":                     (lambda d: d.assign(total_opp=d["total"], pts_opp=d["pts"]), "tied final scores"),
    "wrong winner":            (lambda d: first(d, "won", False), "'won' inconsistent"),
    "rows not mirrored":       (lambda d: first(first(d, "pts_opp", 50.0), "total_opp", 50), "don't mirror"),
    "new column (site change)": (lambda d: d.assign(new_stat=1), "unexpected new columns"),
    "missing column":          (lambda d: d.drop(columns=["ortg"]), "missing columns"),
}


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_is_caught(name, new, existing):
    corrupt, expected_message = CORRUPTIONS[name]
    with pytest.raises(DataValidationError, match=expected_message):
        validate_new_games(corrupt(new.copy()), existing)


def test_game_already_in_csv_is_caught(existing):
    with pytest.raises(DataValidationError, match="already in CSV"):
        validate_new_games(existing.copy(), existing)


def test_combined_duplicates_are_caught(existing):
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_combined(pd.concat([existing, existing]))
