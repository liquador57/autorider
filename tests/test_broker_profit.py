from types import SimpleNamespace

from live import broker


def _deal(position_id, profit, swap=0.0, commission=0.0):
    return SimpleNamespace(position_id=position_id, profit=profit, swap=swap, commission=commission)


class FakeMT5:
    """Mimics MT5 returning every deal in the date range (incl. the deposit), ignoring the position filter."""

    def __init__(self, deals):
        self.deals = deals

    def history_deals_get(self, *args, **kwargs):
        if "position" in kwargs and not args:          # the by-position form filters properly
            return tuple(d for d in self.deals if d.position_id == kwargs["position"])
        return tuple(self.deals)


def test_position_profit_counts_only_that_position(monkeypatch):
    deals = [
        _deal(0, 1000.0),                    # deposit (balance deal)
        _deal(555, 0.0, commission=-0.30),   # entry
        _deal(555, -26.86),                  # stop-loss exit
        _deal(777, 50.0),                    # some other trade
    ]
    monkeypatch.setattr(broker, "_mt5", lambda: FakeMT5(deals))
    assert broker.position_profit(555) == -27.16
