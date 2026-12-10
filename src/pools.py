"""
Candidate pools: the mechanism that makes per-cluster recommendation affordable,
and the measurement that proves it does not cost quality.

THE DESIGN
  A cluster is a CACHE KEY, not a recommendation. Serving a cluster's top-N
  directly would hand every member of a 50,000-person cluster the same list.

      cluster  ->  candidate pool (RECALL)  ->  per-user re-rank (PRECISION)

  The expensive step -- reducing M jobs to a few hundred -- runs once per cluster.
  The cheap step -- re-ranking a few hundred -- runs per user.

THE METRIC
      pool_recall@k = |personal_top_k  INTERSECT  cluster_pool| / k

  Of the k jobs exhaustive per-user ranking would have shown, how many survive in
  the user's pool? This, not silhouette score, is what decides K. Silhouette
  measures cluster geometry and says nothing about recommendation quality.

THE IVF CORRESPONDENCE
      nlist  <->  K          number of clusters
      nprobe <->  soft membership, i.e. how many pools a user blends
      recall <->  pool_recall

  So K is tuned exactly as an inverted-file index is tuned: start near sqrt(N),
  sweep, and read the knee off the curve. Raising nprobe recovers recall lost at
  cluster boundaries WITHOUT raising K -- which is the real justification for soft
  membership, rather than any claim that "people are mixtures".
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from scoring import Scorer

DEFAULT_POOL_SIZE = 500


# ---------------------------------------------------------------------------
# pool construction
# ---------------------------------------------------------------------------

def build_pools(scorer: Scorer, labels: np.ndarray, uids: list[str],
                pool_size: int = DEFAULT_POOL_SIZE, verbose: bool = True):
    """One scoring pass per cluster. Returns {cluster_id: ranked job_id array}."""
    by_cluster: dict[int, list[str]] = {}
    for uid, c in zip(uids, labels):
        by_cluster.setdefault(int(c), []).append(uid)

    pools, t0 = {}, time.time()
    for cid, members in by_cluster.items():
        prof = scorer.cluster_profile(members)
        sc = scorer.score_cluster(prof)
        top = sc.nlargest(min(pool_size, len(sc)), "reciprocal")["job_id"].to_numpy()
        pools[cid] = top
    if verbose:
        el = time.time() - t0
        print(f"[pools] {len(pools)} pools x {pool_size} jobs in {el:.1f}s "
              f"({len(pools)/max(el,1e-9):.0f} clusters/s)")
    return pools


def exhaustive_topk(scorer: Scorer, user_ids: list[str], k: int = 20,
                    verbose: bool = True) -> dict[str, list[str]]:
    """Ground truth for pool recall: what per-user ranking over the WHOLE corpus
    would have returned. This is the thing clustering is allowed to approximate."""
    out, t0 = {}, time.time()
    for u in user_ids:
        sc = scorer.score(u)
        out[u] = sc.nlargest(k, "reciprocal")["job_id"].tolist()
    if verbose:
        el = time.time() - t0
        print(f"[pools] exhaustive top-{k} for {len(user_ids)} users in {el:.1f}s "
              f"({el/max(len(user_ids),1)*1000:.0f} ms/user)")
    return out


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------

def pool_recall(truth: dict[str, list[str]], pools: dict[int, np.ndarray],
                uid_to_clusters: dict[str, list[int]]) -> float:
    """Mean fraction of each user's exhaustive top-k present in their pool(s)."""
    vals = []
    for uid, top in truth.items():
        cids = uid_to_clusters.get(uid, [])
        if not cids:
            continue
        pool = set()
        for c in cids:
            p = pools.get(c)
            if p is not None:
                pool.update(p.tolist())
        vals.append(len(set(top) & pool) / max(len(top), 1))
    return float(np.mean(vals)) if vals else 0.0


def sweep_k(scorer: Scorer, X: np.ndarray, uids: list[str], l0_of_user: pd.Series,
            eval_users: list[str], k_values=(50, 100, 200, 400, 800),
            nprobe_values=(1, 2, 3), topk: int = 20,
            pool_size: int = DEFAULT_POOL_SIZE, verbose: bool = True) -> pd.DataFrame:
    """The central experiment: pool recall against K, at several nprobe settings."""
    from clustering import level1_kmeans, soft_assign

    truth = exhaustive_topk(scorer, eval_users, topk, verbose=verbose)
    eval_idx = {u: i for i, u in enumerate(uids)}
    rows = []

    for K in k_values:
        labels, C, _ = level1_kmeans(X, uids, l0_of_user, target_k=K,
                                     verbose=False)
        n_clusters = len(C)
        t0 = time.time()
        pools = build_pools(scorer, labels, uids, pool_size, verbose=False)
        build_s = time.time() - t0

        for p in nprobe_values:
            idx, _w = soft_assign(X[[eval_idx[u] for u in eval_users]], C, p=p)
            u2c = {u: idx[i].tolist() for i, u in enumerate(eval_users)}
            r = pool_recall(truth, pools, u2c)
            sizes = np.bincount(labels, minlength=n_clusters)
            rows.append({
                "target_k": K, "actual_k": n_clusters, "nprobe": p,
                f"pool_recall@{topk}": round(r, 4),
                "pool_jobs_seen": int(min(pool_size * p, len(scorer.jids))),
                "median_cluster_size": int(np.median(sizes[sizes > 0])),
                "largest_cluster_share": round(sizes.max() / sizes.sum(), 4),
                "gini": round(_gini(sizes[sizes > 0]), 4),
                "pool_build_s": round(build_s, 2),
            })
        if verbose:
            best = max(row[f"pool_recall@{topk}"]
                       for row in rows[-len(nprobe_values):])
            print(f"[pools] K={n_clusters:>4}  best pool_recall@{topk}={best:.3f}  "
                  f"build {build_s:.1f}s")
    return pd.DataFrame(rows)


def sweep_pool_size(scorer, labels, uids, eval_users, X, centroids,
                    sizes=(250, 500, 1000, 1500, 2000, 3000),
                    nprobe: int = 3, topk: int = 20,
                    verbose: bool = True) -> pd.DataFrame:
    """The second lever. K decides how many pools exist; pool_size decides how deep
    each one goes, and it moves recall far harder than K does.

    It is also where the honest limit of this evaluation shows up: on a 9.5k-job
    corpus a pool deep enough for 90% recall is already half the corpus, so the
    narrowing is modest. The mechanism's value scales with corpus size -- see
    """
    from clustering import soft_assign
    truth = exhaustive_topk(scorer, eval_users, topk, verbose=False)
    pos = {u: i for i, u in enumerate(uids)}
    idx, _ = soft_assign(X[[pos[u] for u in eval_users]], centroids, p=nprobe)
    u2c = {u: idx[i].tolist() for i, u in enumerate(eval_users)}
    n_jobs = len(scorer.jids)

    rows = []
    for ps in sizes:
        t0 = time.time()
        pl = build_pools(scorer, labels, uids, pool_size=ps, verbose=False)
        build_s = time.time() - t0
        seen = min(ps * nprobe, n_jobs)
        rows.append({"pool_size": ps, "nprobe": nprobe,
                     f"pool_recall@{topk}": round(pool_recall(truth, pl, u2c), 4),
                     "jobs_seen": seen,
                     "corpus_scanned": round(seen / n_jobs, 4),
                     "pool_build_s": round(build_s, 2)})
        if verbose:
            print(f"[pools] pool_size={ps:>5}  recall={rows[-1][f'pool_recall@{topk}']:.3f}  "
                  f"scans {seen/n_jobs:.1%} of corpus")
    return pd.DataFrame(rows)


def _gini(x: np.ndarray) -> float:
    """Imbalance of cluster sizes. One cluster holding most users is a failure
    mode: its pool is too generic to serve anyone well."""
    if len(x) == 0:
        return 0.0
    s = np.sort(x.astype(float))
    n = len(s)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * s.sum()))


# ---------------------------------------------------------------------------
# cost and latency
# ---------------------------------------------------------------------------

def cost_model(n_users: int, n_jobs: int, k_clusters: int, pool_size: int = 500,
               nprobe: int = 3, ann_query_ms: float = 1.0,
               rerank_ns_per_item: float = 400.0, slate: int = 20) -> pd.DataFrame:
    """Extrapolate the measured design to production scale.

    The row that matters most is the last one. Without clustering, every new
    posting invalidates every user's list -- the system is not write-scalable,
    which is precisely what breaks on a live job board where the corpus churns
    constantly. With clustering, a new posting is compared against K centroids.
    """
    rows = [
        ("ANN queries per refresh", f"{n_users:,}", f"{k_clusters:,}",
         f"{n_users / k_clusters:,.0f}x"),
        ("refresh compute", f"{n_users * ann_query_ms / 1000 / 60:,.1f} min",
         f"{k_clusters * ann_query_ms / 1000:,.1f} s",
         f"{n_users / k_clusters:,.0f}x"),
        ("stored candidate rows", f"{n_users * slate:,}",
         f"{k_clusters * pool_size:,}",
         f"{n_users * slate / max(k_clusters * pool_size, 1):,.1f}x"),
        ("online work per request",
         f"search {n_jobs:,} jobs",
         f"re-rank {min(pool_size * nprobe, n_jobs):,}",
         f"{n_jobs / max(min(pool_size * nprobe, n_jobs), 1):,.0f}x"),
        ("cost of ONE new posting", f"re-evaluate {n_users:,} users",
         f"compare {k_clusters:,} centroids", f"{n_users / k_clusters:,.0f}x"),
    ]
    return pd.DataFrame(rows, columns=["", "without clustering",
                                       "with clustering", "gain"])


def latency_budget(pool_size: int = 500, nprobe: int = 3, dims: int = 33,
                   measured_rerank_ms: float | None = None) -> pd.DataFrame:
    seen = pool_size * nprobe
    rerank = measured_rerank_ms if measured_rerank_ms is not None else seen * dims * 2e-6
    rows = [
        ("cluster lookup (Redis hash)", 0.1),
        (f"fetch {nprobe} pools ({seen:,} jobs, cached)", 1.5),
        ("hard filters (roaring bitmap)", 0.5),
        (f"personal re-rank ({seen:,} items)", round(rerank, 2)),
        ("slate assembly (bands, MMR, company cap)", 0.5),
    ]
    df = pd.DataFrame(rows, columns=["stage", "ms"])
    df.loc[len(df)] = ["TOTAL (p50 estimate)", round(df["ms"].sum(), 2)]
    return df
