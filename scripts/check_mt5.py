"""Print what the bot sees in MT5: account type, symbol spec, history depth."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load  # noqa: E402
from feeds.mt5_data import connect, fetch_m1, verify_server_offset  # noqa: E402

s = load()
try:
    spec, acc = connect(s)
except RuntimeError as e:
    print("NOT READY:", e)
    sys.exit(1)
print(f"account: {acc['login']} @ {acc['server']}  demo={acc['is_demo']}  "
      f"currency={acc['currency']}  balance={acc['balance']}")
print(f"symbol {s.SYMBOL}: {spec}")
obs, exp = verify_server_offset(s.SYMBOL)
print(f"server UTC offset observed={obs:+} expected(NY+7)={exp:+}" + ("" if obs == exp else "  <-- MISMATCH"))
end = datetime.now()
for days in (30, 90, 180, 365):
    df = fetch_m1(s.SYMBOL, end - timedelta(days=days), end)
    first = df.index[0] if len(df) else None
    print(f"M1 history requested {days}d: {len(df)} bars, first={first}")
