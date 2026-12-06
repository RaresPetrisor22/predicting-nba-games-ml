"""Parser regression test on a real saved Basketball Reference page.

Fixture: Brooklyn at Portland, 23 March 2026, POR won 134-99. If Basketball Reference
changes its HTML and a re-saved page stops parsing like this, these tests fail.
"""
from pathlib import Path

import pytest

from src.scraping.parser import parse_game, parse_html, read_line_score

FIXTURE = str(Path(__file__).parent / "fixtures" / "202603230POR.html")


@pytest.fixture(scope="module")
def game():
    full_game, _ = parse_game(FIXTURE)
    return full_game.set_index("team")


def test_line_score_is_read_from_html_comment():
    # The line_score table is hidden inside an HTML comment on Basketball Reference.
    line = read_line_score(parse_html(FIXTURE))
    assert line.set_index("team")["total"].to_dict() == {"BRK": 99, "POR": 134}


def test_one_row_per_team_with_home_flag(game):
    assert set(game.index) == {"BRK", "POR"}
    assert game.loc["POR", "home"] == 1 and game.loc["BRK", "home"] == 0
    assert game.loc["POR", "team_opp"] == "BRK"


def test_team_totals_parsed(game):
    por = game.loc["POR"]
    assert por["pts"] == 134 and por["fg"] == 44 and por["fga"] == 80
    assert por["fg%"] == pytest.approx(0.550)
    assert por["ortg"] == pytest.approx(123.2)
    assert por["mp"] == 240


def test_opponent_columns_mirror_the_other_row(game):
    assert game.loc["POR", "pts_opp"] == game.loc["BRK", "pts"] == 99
    assert game.loc["BRK", "fg_opp"] == game.loc["POR", "fg"]


def test_metadata_and_result(game):
    assert set(game["id"]) == {"202603230POR"}
    assert set(game["date"]) == {"2026-03-23"}
    assert set(game["season"]) == {2026}
    assert bool(game.loc["POR", "won"]) and not bool(game.loc["BRK", "won"])
