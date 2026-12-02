import sqlite3
from config import DB_PATH


def main():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    tables = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    print(f"Found {len(tables)} tables\n")

    for t in tables:
        n = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{t}")')]
        print(f"### {t}  ({n} rows)")
        print("   columns:", ", ".join(cols))

    # One real query = proof the whole pipeline works, with a citation
    print("\n--- Test query: a payout with its creator ---")
    row = cur.execute("""
        SELECT payout_id, creator_id, net_inr, status, approved_by
        FROM payouts LIMIT 1
    """).fetchone()
    print(dict(row))
    print("[SQL: payouts:%s]" % row["payout_id"])

    con.close()


if __name__ == "__main__":
    main()
