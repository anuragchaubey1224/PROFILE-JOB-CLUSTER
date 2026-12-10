# Architecture

## The two requirements

```mermaid
flowchart LR
    R1["1 · Schema<br/>users + jobs, job side<br/>mirrors the user side"]
    R2["2 · Clustering<br/>recommend per cluster,<br/>not per user"]
    R1 --> G["lakhs of users<br/>×<br/>lakhs of jobs"]
    R2 --> G
```

- Requirement 1 is solved by putting users and jobs in **one shared space**.
- Requirement 2 is solved by treating a cluster as a **cache key**, not as an answer.

---

## 1 · Offline build

```mermaid
flowchart TD
    SO["Stack Overflow survey<br/>30,903 responses"] --> TAX
    LI["LinkedIn postings<br/>123,842 postings"] --> TAX
    TAX["taxonomy.py<br/>234 canonical skills<br/>+ IDF over the job corpus"] --> ING
    ING["ingest.py<br/>raw → canonical tables"] --> ARC
    ARC["archetype.py<br/>θ · b · 8 archetype axes"] --> SCO
    ARC --> CLU
    SCO["scoring.py<br/>reciprocal score"]
    CLU["clustering.py<br/>Leiden → K-means"] --> POO
    POO["pools.py<br/>one candidate pool<br/>per cluster"]
```

| Stage | In | Out |
|---|---|---|
| taxonomy | 123,842 postings | 234 skills, 156 of them demanded |
| ingest | 2 raw corpora | 15,556 users · 9,523 jobs · 379k edges |
| archetype | canonical tables | θ per user, b per job, 8 axes on both |
| clustering | user features | 198 clusters |
| pools | clusters | 198 pools × 500 jobs |

**Why only 9,523 of 123,842 postings?** A posting counts as technical when it mentions
≥ 2 canonical skills. The skill extractor *is* the domain filter — no separate classifier.

---

## 2 · One shared space  *(requirement 1)*

```mermaid
flowchart LR
    subgraph U["USER"]
        U1["skills<br/>+ evidence"]
        U2["θ<br/>seniority"]
        U3["8 archetype axes"]
    end
    subgraph J["JOB"]
        J1["skills<br/>+ must-have"]
        J2["b<br/>demandingness"]
        J3["8 archetype axes"]
    end
    U1 <-->|same 234-skill<br/>vocabulary| J1
    U2 <-->|θ − b = reach gap| J2
    U3 <-->|dot product| J3
```

The job schema mirrors the user schema **structurally**, not by convention:

| | user | job |
|---|---|---|
| skills | `user_skill` edge + evidence weight | `job_skill` edge + must-have flag |
| level | `θ` | `b` |
| fit | 8 axes | **the same** 8 axes |
| scale | `org_size` | `company_size`, calibrated to the same buckets |

**8 archetype axes** — identical on both sides:

```
builder_0to1    algorithmic_depth   systems_scale     research_depth
product_sense   process_maturity    risk_tolerance    generalist_breadth
```

`skill` is an **edge table, not a column** — the same person's Python claim can be
verified while their Kubernetes claim is stale, and evidence weight is per claim.

---

## 3 · The score

A job board is two-sided. A recommendation the candidate loves is worthless if no
employer would act on it.

```mermaid
flowchart LR
    A["skill_match<br/>archetype_fit<br/>experience_fit<br/>preference_fit"] --> C["cand_pref<br/>will they apply?"]
    B["shaped gap θ−b<br/>must_have_coverage<br/>archetype_fit"] --> E["emp_pref<br/>will they shortlist?"]
    C --> H["harmonic mean"]
    E --> H
    H --> S["reciprocal score"]
```

```
cand_pref = 0.40·skill + 0.25·archetype + 0.20·experience + 0.15·preference
emp_pref  = σ( 1.60·shape(θ−b) + 2.40·must_have + 1.00·(archetype−0.5) − 1.70 )

reciprocal = 2·cand·emp / (cand + emp)        ← harmonic mean
```

- Harmonic mean is **dominated by the smaller side** — a job you can't get and a job
  you wouldn't want both score near zero.
- `shape()` rises to a sweet spot then **bends back down**: being far over-qualified
  lowers the chance of being shortlisted.

### The reach gap drives the bands

```
  gap = θ_u − b_j   (standard deviations)

  +1.5 ◄──────── too easy ──── drop
  +0.5 ◄──────── safe
  −0.3 ◄──────── target        ← "average and slightly better"
  −1.0 ◄──────── stretch
       ◄──────── out of reach ── drop
```

### Emergent vs policy — be precise

```mermaid
flowchart TD
    SC["score()<br/>never sees the tier"] --> RK["ranking already tiers itself<br/>raw top-20 bar:<br/>−1.33 → −0.18 → +0.55"]
    SL["build_slate<br/>band quotas per tier"] --> MX["slate mix is policy<br/>beginner 40% safe<br/>strong 35% stretch"]
```

- **Ranking is emergent** — no tier branch exists in the scoring path.
- **Slate composition is policy** — a deliberate, inspectable quota table.
- Rules for policy, models for prediction.

---

## 4 · Cluster → pool → re-rank  *(requirement 2)*

The key idea: **a cluster is a cache key, not a recommendation.**

```mermaid
flowchart LR
    subgraph OFF["OFFLINE · per cluster"]
        CEN["centroid"] --> SCAN["score vs all 9,523 jobs"] --> POOL["pool of 500"]
    end
    subgraph ON["ONLINE · per request"]
        REQ["user"] --> LOOK["look up their<br/>3 nearest clusters"] --> RR["re-rank 1,500 jobs"] --> OUT["their own top-20"]
    end
    POOL -.-> LOOK
```

- Cluster gives **recall** (which 500 jobs are worth looking at).
- Per-user re-rank gives **precision** (which 20 of them are theirs).
- Two users in the same cluster get **different lists** — same pool, different ranking.

### Why that works: the centroid is itself a query

The scorer takes a profile vector, not a user id. Feed it a centroid and it scores the
whole corpus — so one pass serves the whole cluster.

### Two-level clustering

```mermaid
flowchart LR
    G["tripartite graph<br/>users + jobs + skills<br/>25,313 nodes · 315,818 edges"] --> L0["L0 · Leiden<br/>136 communities<br/>coarse families"]
    L0 --> L1["L1 · MiniBatch K-means<br/>198 clusters<br/>within each family"]
```

- Graph is **tripartite**, so edges are O(N·s̄) not O(N²) — a user–user graph at
  10⁶ users would be 10¹² edges.
- Clustering feature vector is **33-d**: `8 archetype | 1 θ | 24 skill-SVD`.

### K is tuned like an IVF index

| IVF index | here |
|---|---|
| `nlist` | K (number of clusters) |
| `nprobe` | soft membership — how many clusters a user is matched to |
| recall | `pool_recall@20` |

```
K =  98, nprobe = 3   →  0.868
K = 796, nprobe = 1   →  0.843      ← WORSE, with 8× more clusters
```

- **nprobe is cheaper than K.** Raising K multiplies offline work and stored rows;
  raising nprobe only deepens a re-rank the request is already doing.
- Chosen: **K ≈ 200, nprobe = 3** — just above √N = 125, at the knee of both curves.

---

## 5 · Cost at scale

```mermaid
flowchart LR
    A["per-user<br/>10⁶ × 10⁶"] -->|10¹² scores| B["infeasible"]
    C["per-cluster<br/>K × 10⁶"] -->|K passes offline<br/>+ 1,500 re-ranks online| D["feasible"]
```

| | per user | per cluster |
|---|---|---|
| offline scoring passes | 10⁶ | **K ≈ 1,000** |
| online work per request | full corpus | **1,500 jobs** |
| a new posting costs | N comparisons | **K comparisons** |

---

## 6 · What was measured

All against labels the model never saw.

| Claim | Metric | Result |
|---|---|---|
| Archetype captures company-type fit | AUC vs held-out `OrgSize` | **0.714** (chance 0.50) |
| θ tracks seniority | Spearman vs held-out compensation | **0.419** |
| Clustering costs little quality | score retained vs exhaustive | **99.6%**, top-20 overlap **0.90** |
| Pools recall the right jobs | `pool_recall@20` | **0.904** at 16% of the corpus |
| Recommendations are calibrated | `mean(b) − θ` per tier | **−0.264 → −0.229 → −0.102** |
| Clusters are semantically real | AMI vs held-out `Role` | **0.102** — weak; see README |

```
scoring throughput    7 ms   one user × 9,523 jobs
pool construction     ~100 clusters/second
Leiden partition      136 communities, 0 disconnected, 1.6 s
```
