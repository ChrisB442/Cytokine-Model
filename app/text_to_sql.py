"""
Stretch goal: text-to-SQL over cell_count.db using an LLM.

This is a starting point, not wired into app.py by default, since it needs an
API key. It's here to demonstrate the RAG-adjacent pattern: give the model
your schema as context, let it write SQL, execute it yourself (never let the
model execute arbitrary SQL directly against a real database).

Usage:
    export ANTHROPIC_API_KEY=...
    python app/text_to_sql.py "which patients on miraclib responded?"
"""
import sys
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "cell_count.db"

SCHEMA = """
CREATE TABLE subjects (
    subject TEXT PRIMARY KEY, project TEXT, condition TEXT,
    age INTEGER, sex TEXT, treatment TEXT
);
CREATE TABLE samples (
    sample TEXT PRIMARY KEY, subject TEXT REFERENCES subjects(subject),
    sample_type TEXT, time_from_treatment_start INTEGER, response TEXT,
    b_cell INTEGER, cd8_t_cell INTEGER, cd4_t_cell INTEGER,
    nk_cell INTEGER, monocyte INTEGER
);
"""


def question_to_sql(question: str) -> str:
    """Ask an LLM to turn a plain-English question into a SQL query.

    Swap in whichever SDK/provider you have a key for, e.g.:

        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=300,
            messages=[{
                "role": "user",
                "content": (
                    f"Given this SQLite schema:\\n{SCHEMA}\\n\\n"
                    f"Write ONE SQL query (no explanation, no markdown fences) "
                    f"that answers: {question}"
                ),
            }],
        )
        return resp.content[0].text.strip()
    """
    raise NotImplementedError(
        "Wire up your LLM client of choice here (see docstring for an example)."
    )


def run_query(sql: str):
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return cols, rows
    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app/text_to_sql.py '<question>'")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    sql = question_to_sql(question)
    print(f"Generated SQL:\n  {sql}\n")
    cols, rows = run_query(sql)
    print(cols)
    for row in rows:
        print(row)
