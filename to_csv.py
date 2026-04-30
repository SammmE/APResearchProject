"""Export every SQLite table in a database to individual CSV files."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path


def get_table_names(conn: sqlite3.Connection) -> list[str]:
    """Return all non-internal table names."""
    rows = conn.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
    ).fetchall()
    return [row[0] for row in rows]


def get_column_names(conn: sqlite3.Connection, table_name: str) -> list[str]:
    """Return column names for a specific table."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return [row[1] for row in rows]


def export_table(conn: sqlite3.Connection, table_name: str, output_path: Path) -> int:
    """Export one table to CSV and return the number of rows written."""
    column_names = get_column_names(conn, table_name)
    if not column_names:
        return 0

    row_count = 0
    query = f"SELECT * FROM {table_name}"
    cursor = conn.execute(query)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(column_names)

        while True:
            rows = cursor.fetchmany(1000)
            if not rows:
                break
            writer.writerows(rows)
            row_count += len(rows)

    return row_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export all SQLite tables into separate CSV files."
    )
    parser.add_argument(
        "--db",
        default="data.db",
        help="Path to SQLite database file (default: data.db).",
    )
    parser.add_argument(
        "--out",
        default="csv_export",
        help="Output directory for CSV files (default: csv_export).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db)
    out_dir = Path(args.out)

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        table_names = get_table_names(conn)
        if not table_names:
            print("No user tables found in database.")
            return

        print(f"Found {len(table_names)} tables.")
        for table_name in table_names:
            output_path = out_dir / f"{table_name}.csv"
            rows_written = export_table(conn, table_name, output_path)
            print(f"Exported {table_name}: {rows_written} rows -> {output_path}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
