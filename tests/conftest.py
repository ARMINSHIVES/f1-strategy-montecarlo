"""Tests run offline on four cached races (2021 rounds 19-22)."""

from pathlib import Path

import pytest

from f1mc import data, decide, history

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def tables():
    return data.load(FIXTURES)


@pytest.fixture(scope="session")
def stats(tables):
    return history.all_stats(tables, cache=None)


@pytest.fixture(scope="session")
def abu_dhabi(tables, stats):
    """Enriched laps, priors from the three earlier fixture races, and the circuit."""
    return decide.setup(tables, "2021_22", stats)


@pytest.fixture(scope="session")
def lap52(abu_dhabi):
    df, pr, circuit = abu_dhabi
    return decide.state_at(df, 52, pr, circuit), pr
