from config import load
from live import journal


def test_journal_roundtrip(tmp_path):
    s = load(DATA_DIR=tmp_path)
    journal.append(s, {"type": "sweep", "msg": "PDL swept"})
    journal.append(s, {"type": "placed", "entry": 2402.0})
    ev = journal.read_all(s)
    assert [e["type"] for e in ev] == ["sweep", "placed"]
    assert "ts" in ev[0] and ev[1]["entry"] == 2402.0
    assert len(journal.read_today(s)) == 2


def test_journal_missing_file_is_empty(tmp_path):
    assert journal.read_all(load(DATA_DIR=tmp_path)) == []
