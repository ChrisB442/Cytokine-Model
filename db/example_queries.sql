-- Example queries to practice against cell_count.db
-- Run with: sqlite3 cell_count.db < db/example_queries.sql
-- or open interactively: sqlite3 cell_count.db

-- 1. How many subjects per condition?
SELECT condition, COUNT(*) AS n_subjects
FROM subjects
GROUP BY condition;

-- 2. Average cell counts by treatment response (join subjects + samples)
SELECT s.response,
       AVG(s.b_cell)      AS avg_b_cell,
       AVG(s.cd8_t_cell)  AS avg_cd8_t_cell,
       AVG(s.cd4_t_cell)  AS avg_cd4_t_cell,
       AVG(s.nk_cell)     AS avg_nk_cell,
       AVG(s.monocyte)    AS avg_monocyte
FROM samples s
WHERE s.response IN ('yes', 'no')
GROUP BY s.response;

-- 3. Which subjects on miraclib responded, sorted by age?
SELECT su.subject, su.age, su.condition, s.time_from_treatment_start, s.response
FROM subjects su
JOIN samples s ON su.subject = s.subject
WHERE su.treatment = 'miraclib' AND s.response = 'yes'
ORDER BY su.age DESC;

-- 4. Sample counts per project
SELECT su.project, COUNT(s.sample) AS n_samples
FROM subjects su
JOIN samples s ON su.subject = s.subject
GROUP BY su.project;

-- 5. Cell population trend for a single subject over time
SELECT time_from_treatment_start, b_cell, cd8_t_cell, cd4_t_cell, nk_cell, monocyte
FROM samples
WHERE subject = 'sbj000'
ORDER BY time_from_treatment_start;
