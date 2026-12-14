import pytest
from config import load
from live.broker import guard_account


def test_guard_blocks_real_account():
    with pytest.raises(RuntimeError, match="real"):
        guard_account({"is_demo": False}, load())


def test_guard_allows_demo():
    guard_account({"is_demo": True}, load())


def test_guard_allows_real_only_when_trader_enables():
    guard_account({"is_demo": False}, load(ALLOW_LIVE=True))
