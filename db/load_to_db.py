"""
Load cell-count.csv into a SQLite database with a normalized schema.

Run: python db/load_to_db.py

Why normalize instead of one flat table? Practice: the raw CSV repeats
subject-level fields (age, sex, condition, treatment) on every row. Splitting
into `subjects` and `samples` tables is the kind of schema design + join
practice that's directly transferable to a real relational database.
"""
import sqlite3
import pandas as pd
from pathlib import Path

CSV_PATH = Path(__file__).parent.parent / "data" / "cell-count.csv"
DB_PATH = Path(__file__).parent.parent / "cell_count.db"

CELL_COLUMNS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]


def main():
    df = pd.read_csv(CSV_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        DROP TABLE IF EXISTS samples;
        DROP TABLE IF EXISTS subjects;

        CREATE TABLE subjects (
            subject         TEXT PRIMARY KEY,
            project         TEXT,
            condition       TEXT,
            age             INTEGER,
            sex             TEXT,
            treatment       TEXT
        );

        CREATE TABLE samples (
            sample                      TEXT PRIMARY KEY,
            subject                     TEXT REFERENCES subjects(subject),
            sample_type                 TEXT,
            time_from_treatment_start   INTEGER,
            response                    TEXT,
            b_cell                      INTEGER,
            cd8_t_cell                  INTEGER,
            cd4_t_cell                  INTEGER,
            nk_cell                     INTEGER,
            monocyte                    INTEGER
        );
        """
    )

    subjects = (
        df[["subject", "project", "condition", "age", "sex", "treatment"]]
        .drop_duplicates(subset="subject")
    )
    subjects.to_sql("subjects", conn, if_exists="append", index=False)

    sample_cols = ["sample", "subject", "sample_type", "time_from_treatment_start", "response"] + CELL_COLUMNS
    df[sample_cols].to_sql("samples", conn, if_exists="append", index=False)

    conn.commit()

    # sanity check
    n_subjects = cur.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
    n_samples = cur.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    print(f"Loaded {n_subjects} subjects and {n_samples} samples into {DB_PATH}")

    conn.close()


if __name__ == "__main__":
    main()
