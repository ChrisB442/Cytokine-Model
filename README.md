# Cell Count Project — Learning Sandbox

A single project built around one CSV (`data/cell-count.csv`, from a Teiko technical
interview) that touches most of the skills in a typical clinical data science /
software engineering job posting: SQL, pandas/scikit-learn, PyTorch, a Streamlit web
app, Docker, and Git — without the overhead of medical imaging data.

## The data

Immune cell population counts (b_cell, cd8_t_cell, cd4_t_cell, nk_cell, monocyte) for
~3,500 subjects across three trial projects, some with cancer (melanoma, carcinoma)
on one of two drugs (`miraclib`, `phauximab`), some healthy controls. Cancer patients
have a `response` label (yes/no) and multiple timepoints
(`time_from_treatment_start`), so there's a real "did the treatment work" prediction
problem hiding in here, plus longitudinal trends per patient.

## Suggested build order

1. **`db/load_to_db.py`** — load the CSV into SQLite with a clean schema. Practice
   writing SQL: `SELECT`, `GROUP BY`, joins across `subjects` and `samples`.
2. **`src/eda.py`** — pandas exploration: cell population distributions by
   condition/response.
3. **`src/train_sklearn.py`** — baseline RandomForest predicting `response` from cell
   counts. Get a working, boring model first.
4. **`src/train_torch.py`** — the same problem as a small PyTorch MLP. The point
   isn't that deep learning is the right tool for 5-feature tabular data (it isn't —
   a random forest will likely beat it) — it's reps with the PyTorch training loop,
   tensors, and GPU-vs-CPU device handling, which transfers directly to imaging work
   later.
5. **`app/app.py`** — Streamlit app: pick a subject, see their cell population trends
   over time, and get a live prediction from the trained model.
6. **`Dockerfile`** — containerize the app so it runs identically on your laptop and
   on a cloud VM.
7. **Deploy** — spin up a free-tier cloud VM, SSH in, install Docker, `docker run`
   the image. Now you've touched Linux/SSH and cloud deployment too.
8. **Stretch: text-to-SQL** — a small LLM-backed feature that turns a plain-English
   question ("which patients on miraclib responded?") into a SQL query against the
   database. See `app/text_to_sql.py` for a starting point (needs an API key, not
   wired up by default).

Commit after each numbered step — a real commit history is more convincing in an
interview than one big initial commit.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python db/load_to_db.py
python src/train_sklearn.py
python src/train_torch.py
streamlit run app/app.py
```

## Docker

```bash
docker build -t cell-count-app .
docker run -p 8501:8501 cell-count-app
```
