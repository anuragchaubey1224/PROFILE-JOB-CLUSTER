# Profile–Job Matching & User Clustering

A matching engine and clustering design for a job platform, built and measured against
real data.

**[ARCHITECTURE.md](ARCHITECTURE.md)** — the design in diagrams.
**[notebooks/demo.ipynb](notebooks/demo.ipynb)** — the walkthrough, pre-executed.

---

## The brief

1. A **schema** for users and jobs, the job side matching the user side, so each user
   can be shown jobs that suit them.
2. **Clustering** users so recommendations are computed per *cluster* rather than per
   user — with a hint that a graph / node representation might fit.

*"Suits them"* was left undefined. Three design choices fill that gap, and **all three
are mine, not requirements**:

| Idea | One line |
|---|---|
| **Fit ≠ qualification** | Users *and* jobs are projected into one shared 8-axis archetype space, so "suits early-stage startups" is a dot product, not a rule. This is also *how* the job schema mirrors the user schema. |
| **Matching is reciprocal** | Candidate-side and employer-side preference combined by harmonic mean. Tiering is emergent: `score()` never sees the tier, yet the bar of a user's raw top-20 rises with it. |
| **A cluster is a cache key** | Clusters give recall (a candidate pool); a cheap per-user re-rank gives precision. K is tuned on *pool recall*, exactly as an IVF index's `nlist` is tuned. |

---

## Results

Measured against labels the model never saw.

| What | Result |
|---|---|
| Archetype predicts held-out `OrgSize` | **AUC 0.714** vs 0.50 chance, n = 10,631 |
| θ tracks held-out compensation | Spearman **0.419** |
| Clustering vs exhaustive ranking | **99.6%** of score retained, **0.90** top-20 overlap |
| Pool recall | **0.904** at 16% of the corpus scanned |
| Calibration — `mean(b) − θ` per tier | **−0.264 → −0.229 → −0.102**, monotonic |
| Leiden partition | 136 communities, **0 disconnected**, 1.6 s |
| Scoring throughput | **7 ms** for one user × 9,523 jobs |

**The central result — `nprobe` is a cheaper lever than `K`:**

```
K =  98, nprobe = 3   →  pool_recall@20 = 0.868
K = 796, nprobe = 1   →  pool_recall@20 = 0.843     WORSE, with 8× more clusters
```

Raising K multiplies offline work and stored rows; raising `nprobe` only deepens a
re-rank the request is already doing. **Chosen: K ≈ 200, nprobe = 3** — just above
√N = 125, at the knee of both curves.

---

## Data

| Role | Source | Why |
|---|---|---|
| Users | Stack Overflow Developer Survey 2026 — 30,903 responses | Engineering-native, and carries `OrgSize`: a real startup-vs-large-company label on the same population as the features |
| Jobs | LinkedIn Job Postings — 123,842 postings | Real postings with company size, experience level, salary, full text |

No join between the two is required or claimed — they are two corpora of two different
entity types. Three held-out labels come free: `OrgSize`, `Role`, `ConvertedCompYearly`.
They are declared `EVAL_ONLY_FIELDS` in `src/schema.py`, and `assert_no_leakage()`
raises if one reaches a feature matrix — leakage is prevented by the schema, not by
remembering.

After the technical filter: **15,556 users · 9,523 jobs · 234 skills · 379,285 edges**.

---

## Run it

```bash
pip install -r requirements.txt

python3 src/schema.py       # builds + verifies the database, prints the tables
python3 src/taxonomy.py     # extracts skills from 123,842 postings   (~2 min)
python3 src/ingest.py       # raw -> canonical tables
python3 src/pipeline.py     # vectors -> clusters -> pools -> results/ (~60 s)
```

### Check it

```bash
python3 src/selftest.py     # 26 invariant checks over the built artefacts
```

Not unit tests — these are the properties the design *claims*, checked against the data
on disk: that θ and b really are standardised, that users and jobs carry the same eight
axes, that no cluster is a singleton, and that **there is no `if tier == ...` in the
scoring path** (that one greps the source, so the claim cannot quietly stop being true).

### See it work

```bash
python3 src/demo.py             # one real user per tier, side by side
python3 src/demo.py --cluster   # per-cluster serving, end to end
python3 src/demo.py --user so_1 # a specific user
```

`--cluster` is the one to watch: it builds a 500-job pool for a cluster once, then
re-ranks two of its members in ~2 ms each — and they get **different** lists. That is
requirement 2 in ten lines of output.

---

## Layout

```
ARCHITECTURE.md       the design in diagrams
src/schema.py         requirement 1 — Pydantic models + executable DDL, 14 tables
src/taxonomy.py       shared vocabulary, IDF, technical-posting filter
src/ingest.py         raw -> canonical, entity resolution, scale calibration
src/archetype.py      θ (user level), b (job bar), 8 archetype axes on both sides
src/scoring.py        reciprocal matching, bands, slate assembly
src/clustering.py     requirement 2 — tripartite graph, Leiden L0, K-means L1
src/pools.py          candidate pools, the K and pool_size sweeps, cost model
src/evaluate.py       every number measured against a held-out label
src/pipeline.py       end-to-end runner
src/demo.py           live demo — slates per tier, and per-cluster serving
src/selftest.py       invariant checks
notebooks/demo.ipynb  the walkthrough, pre-executed
results/              generated tables and metrics
```

---

## Design notes

- **`user_skill` is an edge table, not a column.** The same user's Python claim may be
  verified while their Kubernetes claim is stale — evidence weight is per *claim*.
- **Hard constraints filter, soft preferences score.** Merging them is how people get
  shown jobs they cannot take.
- **Rules for policy, models for prediction.** Visa eligibility is a rule. Whether
  somebody suits an early-stage team is a prediction.
- **The skill extractor doubles as the domain filter.** A posting with ≥ 2 canonical
  skills is technical; no separate classifier is needed.
- **Company size was calibrated, not guessed.** The source stores an integer code; its
  meaning was recovered by joining employee counts, which is what puts both corpora on
  one company-scale axis.
- **Skill false positives were found by audit.** `Assembly` appeared alone in 448 of 495
  postings — *assembly line*, not x86. Also caught: `Spring 2025`, `Elk River, MN`,
  OpenText `VIM`, and "ability to **react** quickly".

---

## Known limits

**No interaction data exists for this population**, so the scoring weights are priors
rather than fitted — the *components* are validated, the *weights* are not. Users and
jobs come from different corpora, so no person-to-posting ground truth exists and match
quality is never claimed as measured.

**Clusters are not semantically clean, and that is a ceiling, not a bug.** AMI against
held-out `Role` is **0.102**; a supervised classifier that has *seen* the labels reaches
only **0.164** from the same features, so the clustering already captures 62% of what is
extractable. 28% of users are "Developer, full-stack" — a role defined by spanning every
stack — and another 12% are *Student*, *Engineering manager* or *Academic researcher*,
which no skill vector distinguishes. Role coherence needs better data, not a better
algorithm.

**The technical filter admits some non-engineering roles.** Requiring ≥ 2 canonical
skills lets through a *Manufacturing Engineer* that mentions tooling. The fix is a
title-side classifier rather than a threshold; not built here.

**A thin posting looks like an easy one, and weak users absorb the error.** 25.6% of
postings yield exactly 2 skills, and their seniority mix (66% senior) matches the rest
of the corpus (70%) — they are ordinary jobs read badly. Low skill mass gives them a low
`b_j`, and the reach gap sends low-`b_j` jobs to low-`θ` users, so a weak user's slate
averages 2.28 extracted skills per job against a corpus mean of 4.72. Shrinking mass
toward the corpus mean by evidence count was implemented and measured: it helps
(2.28 → 2.59) but inverts the beginner/average offsets and costs `pool_recall@20`
0.904 → 0.899, so it is not shipped. The real fix is upstream extraction.

**Two scoring terms are weaker than their weights suggest.** `must_have_coverage`
correlates **0.875** with `skill_match`, because 89% of extracted job skills are flagged
must-have — so `beta_musthave`, the largest coefficient, partly pays twice for the same
evidence. `preference_fit` correlates **0.016** with the final rank: the corpus records
only remote/not, so it has nothing to separate. Both are weights waiting on data, not
formula errors.

**Every user-skill edge carries the same proficiency and evidence.** The schema stores
them per *claim* — the point being that a verified Python claim and a stale Kubernetes
one should differ — but this corpus has a single source that asks only "have you worked
with this", so both are constants and cancel out downstream. The mechanism is built and
inert until a second source exists.

**Normalisation is transductive.** `_z` and `_unit` read population statistics, so a
user's `θ` and archetype shift when the corpus around them changes — measured at 0.030
sd on average when recomputed on half the corpus. Small, but it means a new signup
cannot be scored without recomputing. Production form: fit the statistics on a reference
snapshot and apply them; the formulas do not change.

**65 postings (0.7%) carry no company** in the source data. They are kept rather than
dropped, and the archetype axes that need company size fall back to a neutral 0.5.
`selftest.py` asserts this stays under 2%.

**At 9,523 jobs the pool mechanism cannot show its full value** — a pool deep enough for
90% recall is already 16% of the corpus. The gap closes as the corpus grows.
