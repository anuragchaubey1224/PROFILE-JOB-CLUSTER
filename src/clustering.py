"""
Two-level clustering: structure from a graph, serving from centroids.

  L0  Leiden on a tripartite User--Skill--Job graph  ->  role families
      Communities contain users AND jobs, because both connect to the same skill
      nodes. The skill vocabulary IS the shared schema, so clustering and
      candidate generation become one operation.

  L1  MiniBatchKMeans within each family over [archetype (+) theta (+) skill SVD]
      -> micro-clusters such as "startup-leaning backend, 2-5 yrs"

WHY BOTH
  Leiden discovers structure without being told how many groups exist, but it
  FAILS AT COLD START: a new user has no edges, so there is nothing to detect.
  KMeans centroids assign a new user in O(K*d) and support incremental partial_fit.
  Each is used where it is strongest.

WHY LEIDEN AND NOT LOUVAIN
  Traag et al. (2019) proved Louvain can produce arbitrarily badly connected
  communities -- up to 25% badly connected and 16% disconnected in their
  experiments. A disconnected cluster is a group whose members have no relation to
  one another, so its candidate pool serves nobody: Louvain's failure mode is
  exactly pool-recall collapse. Louvain is kept as a BASELINE so the comparison is
  measured rather than asserted.

WHY EDGES ARE IDF-WEIGHTED
  Skill nodes are hubs. Unweighted, "Python" would connect most of the graph and
  collapse it into one community. Weighting each edge by skill rarity means a
  shared scarce skill counts for far more than a shared ubiquitous one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from scipy import sparse

from schema import ARCHETYPE_DIMS
from taxonomy import SkillTaxonomy

MIN_FAMILY_USERS = 40        # below this a family is not split further
SVD_COMPONENTS = 24


# Clusters per family. The size target is what the cost model is built on, so it is
# honoured at every scale -- an earlier version capped k at 200, which quietly turned
# 120-user clusters into 5,000-user ones at a million users and would have invalidated
# every pool-recall number measured here. The ceiling that remains is the IVF rule of
# thumb (sqrt(N) .. 4*sqrt(N) centroids), which grows with the corpus instead of
# fighting it.
def _k_for(n_users: int, users_per_cluster: int) -> int:
    """Clusters for one family: the size target, bounded by 4*sqrt(n)."""
    by_size = n_users // max(users_per_cluster, 1)
    by_ivf = int(4 * np.sqrt(max(n_users, 1)))
    return max(2, min(by_size, by_ivf))


@dataclass
class GraphBuild:
    graph: object                  # igraph.Graph
    node_names: list[str]
    index: dict[str, int]
    n_users: int
    n_jobs: int
    n_skills: int


# ---------------------------------------------------------------------------
# L0 -- tripartite graph + community detection
# ---------------------------------------------------------------------------

def build_tripartite(user_skill: pd.DataFrame, job_skill: pd.DataFrame,
                     tax: SkillTaxonomy, verbose: bool = True) -> GraphBuild:
    """User--Skill--Job graph. Edge weight = skill rarity (times importance).

    Note the size: edges are O(N * skills_per_user + M * skills_per_job), NOT the
    O(N^2) of a user-user similarity graph. That is what makes this tractable at
    a million users.
    """
    import igraph as ig

    users = sorted(user_skill["user_id"].unique())
    jobs = sorted(job_skill["job_id"].unique())
    skills = sorted(set(user_skill["skill_id"]) | set(job_skill["skill_id"]))

    names = users + jobs + ["sk::" + s for s in skills]
    index = {n: i for i, n in enumerate(names)}

    edges, weights = [], []
    for uid, sid in zip(user_skill["user_id"], user_skill["skill_id"]):
        w = tax.idf(sid)
        if w > 0:
            edges.append((index[uid], index["sk::" + sid]))
            weights.append(w)
    for jid, sid, imp in zip(job_skill["job_id"], job_skill["skill_id"],
                             job_skill["importance"]):
        w = tax.idf(sid) * float(imp)
        if w > 0:
            edges.append((index[jid], index["sk::" + sid]))
            weights.append(w)

    g = ig.Graph(n=len(names), edges=edges, directed=False)
    g.es["weight"] = weights
    g.vs["name"] = names
    if verbose:
        print(f"[cluster] tripartite graph: {g.vcount():,} nodes "
              f"({len(users):,} users + {len(jobs):,} jobs + {len(skills)} skills), "
              f"{g.ecount():,} edges")
    return GraphBuild(g, names, index, len(users), len(jobs), len(skills))


def leiden_l0(gb: GraphBuild, resolution: float = 1.0, seed: int = 42,
              verbose: bool = True) -> pd.Series:
    """Leiden communities. Returns node_name -> community id."""
    import leidenalg as la

    part = la.find_partition(
        gb.graph, la.RBConfigurationVertexPartition,
        weights=gb.graph.es["weight"], resolution_parameter=resolution, seed=seed)
    labels = np.array(part.membership)
    if verbose:
        print(f"[cluster] Leiden: {len(set(labels))} communities, "
              f"modularity {part.modularity:.4f}")
    return pd.Series(labels, index=gb.node_names, name="l0")


def louvain_l0(gb: GraphBuild, seed: int = 42, verbose: bool = True) -> pd.Series:
    """networkx Louvain, kept purely as the baseline for the comparison."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(gb.graph.vcount()))
    G.add_weighted_edges_from(
        [(e.source, e.target, w) for e, w in zip(gb.graph.es, gb.graph.es["weight"])])
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    labels = np.empty(gb.graph.vcount(), dtype=int)
    for cid, members in enumerate(comms):
        for m in members:
            labels[m] = cid
    if verbose:
        print(f"[cluster] Louvain (baseline): {len(comms)} communities")
    return pd.Series(labels, index=gb.node_names, name="l0_louvain")


def connectivity_report(gb: GraphBuild, labels: pd.Series) -> dict:
    """How many communities are internally disconnected?

    This is the concrete reason Leiden is preferred: a disconnected community's
    candidate pool is meaningless to its members.
    """
    import igraph as ig

    lab = labels.reindex(gb.node_names).values
    bad = 0
    sizes = []
    for cid in np.unique(lab):
        members = np.flatnonzero(lab == cid)
        sizes.append(len(members))
        if len(members) > 1:
            sub = gb.graph.subgraph(members.tolist())
            if not sub.is_connected():
                bad += 1
    n = len(sizes)
    return {"communities": n, "disconnected": bad,
            "disconnected_pct": bad / n if n else 0.0,
            "largest_share": max(sizes) / sum(sizes) if sizes else 0.0}


# ---------------------------------------------------------------------------
# L1 -- micro-clusters within each family
# ---------------------------------------------------------------------------

# Feature weights for the L1 clustering space, TUNED ON POOL RECALL rather than
# guessed. The first version weighted skills hardest (0.5 / 0.5 / 1.5), on the
# intuition that "similar skills" is what makes users similar. Measured over four
# independent evaluation samples, that intuition was wrong:
#
#     weights (arch/theta/skill)     pool_recall@20
#     0.5 / 0.5 / 1.5  (first guess)     0.724
#     0.3 / 0.3 / 2.5  (skill-heavy)     0.595
#     0.0 / 0.0 / 1.5  (skill only)      0.544
#     1.0 / 2.0 / 1.5  (chosen)          0.828      +0.104, consistent in all 4
#
# The reason is visible in the scorer: ranking is dominated by the reach gap
# (theta_u - b_j), so users who share a LEVEL share their top jobs more than users
# who share a stack do.
W_ARCHETYPE = 1.0
W_THETA = 2.0
W_SKILL = 1.5


def build_job_space(scorer, uids: list[str], m_top: int = 100,
                    n_components: int = 128, seed: int = 42,
                    verbose: bool = True) -> np.ndarray:
    """Represent each user by the jobs they actually rank highest.

    Pool recall asks one question -- do a cluster's members want the same jobs? -- so
    this clusters them on exactly that, rather than on profile attributes that merely
    correlate with it. Ranks are log-discounted, so the top of a user's list counts for
    more than its tail.

    MEASURED (15,556 users, K=198, nprobe=3, pool_size=500):

        profile only                   pool_recall 0.827   AMI 0.0984
        job space only                 pool_recall 0.884   AMI 0.0959
        profile + 2.0x job space       pool_recall 0.895   AMI 0.0999   <- best on both

    WHAT IT COSTS, which is the part that decides whether to switch it on.
    Building this needs ONE exhaustive scoring pass per user: 149 s for 15.5k users
    against 9.5k jobs, and roughly 280 core-hours for 10^6 users against 10^6 jobs.
    That is the very cost clustering exists to amortise, so the trade is only worth
    making when re-clustering is rare relative to serving.

    It is per user ONCE, not per refresh -- a new posting still costs K centroid
    comparisons, so the amortisation argument itself survives. But a corpus that churns
    fast enough to need frequent re-clustering would pay this repeatedly, and then
    profile-only features are the better engineering. Hence: off by default.
    """
    import time
    from scipy import sparse as _sp
    from sklearn.decomposition import TruncatedSVD as _SVD

    t0 = time.time()
    disc = 1.0 / np.log2(np.arange(m_top) + 2)
    rows, cols, vals = [], [], []
    for i, u in enumerate(uids):
        a = scorer.score(u)["reciprocal"].to_numpy()
        k = min(m_top, len(a) - 1)
        top = np.argpartition(-a, k)[:k]
        top = top[np.argsort(-a[top])]
        rows.extend([i] * len(top)); cols.extend(top.tolist())
        vals.extend(disc[:len(top)].tolist())
    J = _sp.csr_matrix((vals, (rows, cols)), shape=(len(uids), len(scorer.jids)))

    k = min(n_components, max(2, min(J.shape) - 1))
    S = _SVD(n_components=k, random_state=seed).fit_transform(J)
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    if verbose:
        print(f"[cluster] job space: top-{m_top} for {len(uids):,} users, "
              f"{k} dims, {time.time() - t0:.0f}s")
    return S.astype(np.float32)


def user_features(users: pd.DataFrame, user_skill: pd.DataFrame,
                  user_arch: pd.DataFrame, user_vec: pd.DataFrame,
                  tax: SkillTaxonomy, n_components: int = SVD_COMPONENTS,
                  job_space: np.ndarray | None = None,
                  w_job_space: float = 2.0):
    """[archetype (8) | theta (1) | skill SVD (n)] -- the L1 clustering space.

    Clustering uses only STABLE profile attributes. Behaviour is deliberately
    excluded: a user whose cluster changes on every click invalidates their cached
    pool constantly, which defeats the purpose of clustering at all.
    """
    uids = users["user_id"].tolist()
    sids = sorted(tax.skills)
    si = {s: i for i, s in enumerate(sids)}
    ui = {u: i for i, u in enumerate(uids)}

    d = user_skill[user_skill["user_id"].isin(ui) & user_skill["skill_id"].isin(si)]
    M = sparse.csr_matrix(
        (np.array([max(tax.idf(s), 0.01) for s in d["skill_id"]]),
         (d["user_id"].map(ui).values, d["skill_id"].map(si).values)),
        shape=(len(uids), len(sids)))

    k = min(n_components, max(2, min(M.shape) - 1))
    svd = TruncatedSVD(n_components=k, random_state=42)
    S = svd.fit_transform(M)
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)

    A = user_arch.set_index("user_id").reindex(uids)[list(ARCHETYPE_DIMS)].fillna(0.5).values
    T = user_vec.set_index("user_id").reindex(uids)[["theta"]].fillna(0).values

    X = np.hstack([(A - 0.5) * (W_ARCHETYPE / 0.5), T * W_THETA, S * W_SKILL])
    if job_space is not None:
        # The profile half is kept, not replaced: it is what a brand-new user has
        # before anything has been scored for them, and it anchors the representation
        # against job-corpus churn. See build_job_space for the cost this carries.
        X = np.hstack([X, job_space * w_job_space])
    return X.astype(np.float32), uids, svd


def level1_kmeans(X: np.ndarray, uids: list[str], l0_of_user: pd.Series,
                  users_per_cluster: int = 120, target_k: int | None = None,
                  seed: int = 42, verbose: bool = True):
    """MiniBatchKMeans inside each L0 family.

    K per family is proportional to family size, following the IVF convention of
    sizing the partition to the data rather than to a single global guess. Pass
    `target_k` to pin the TOTAL number of micro-clusters -- that is what pools.py
    sweeps when tuning on pool recall.
    """
    fam = l0_of_user.reindex(uids).fillna(-1).astype(int).values
    labels = np.full(len(uids), -1, dtype=int)
    centroids, meta = [], []
    next_id = 0

    if target_k is not None:
        users_per_cluster = max(2, len(uids) // max(target_k, 1))

    # Families too small to partition are pooled and clustered TOGETHER rather than
    # each becoming its own cluster. One cluster per tiny family produced singletons,
    # and a singleton cluster is a contradiction: its pool is just that user's
    # personal ranking, so it carries all of the cost of clustering and none of the
    # amortisation.
    small_families = [f for f in np.unique(fam)
                      if (fam == f).sum() < MIN_FAMILY_USERS]
    residual = np.flatnonzero(np.isin(fam, small_families))
    if len(residual):
        k_res = max(1, _k_for(len(residual), users_per_cluster) // 2)
        if k_res > 1 and len(residual) >= k_res:
            km = MiniBatchKMeans(n_clusters=k_res, random_state=seed, n_init=5,
                                 batch_size=1024, max_iter=120)
            sub = km.fit_predict(X[residual])
            for j in range(k_res):
                sel = residual[sub == j]
                if not len(sel):
                    continue
                labels[sel] = next_id
                centroids.append(km.cluster_centers_[j])
                meta.append({"cluster_id": next_id, "l0": -1, "size": len(sel),
                             "source": "pooled_small_families"})
                next_id += 1
        else:
            labels[residual] = next_id
            centroids.append(X[residual].mean(axis=0))
            meta.append({"cluster_id": next_id, "l0": -1, "size": len(residual),
                         "source": "pooled_small_families"})
            next_id += 1

    for f in np.unique(fam):
        idx = np.flatnonzero(fam == f)
        if len(idx) < MIN_FAMILY_USERS:
            continue
        k = _k_for(len(idx), users_per_cluster)
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3,
                             batch_size=1024, max_iter=200)
        sub = km.fit_predict(X[idx])
        for j in range(k):
            labels[idx[sub == j]] = next_id
            centroids.append(km.cluster_centers_[j])
            meta.append({"cluster_id": next_id, "l0": int(f),
                         "size": int((sub == j).sum())})
            next_id += 1

    C = np.vstack(centroids).astype(np.float32)
    if verbose:
        sizes = np.array([m["size"] for m in meta])
        print(f"[cluster] L1: {len(meta)} micro-clusters | "
              f"size min {sizes.min()} median {int(np.median(sizes))} max {sizes.max()}")
    return labels, C, pd.DataFrame(meta)


def soft_assign(X: np.ndarray, C: np.ndarray, p: int = 3):
    """Top-p nearest centroids with softmax weights.

    This is the `nprobe` of an IVF index. p=1 is hard assignment; raising p
    recovers recall lost at cluster boundaries without increasing K.
    """
    # Always the gram form. The obvious alternative -- broadcasting X against C --
    # materialises an (N, K, D) array, so it is worst exactly where it looks safest:
    # at K=64, N=1e6 it needs 17 GB where this needs 0.5 GB.
    d2 = (np.einsum("ij,ij->i", X, X)[:, None]
          - 2 * X @ C.T + np.einsum("ij,ij->i", C, C)[None, :])
    p = min(p, C.shape[0])
    idx = np.argpartition(d2, p - 1, axis=1)[:, :p]
    take = np.take_along_axis(d2, idx, axis=1)
    order = np.argsort(take, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    take = np.take_along_axis(take, order, axis=1)
    w = np.exp(-take / (take[:, :1] + 1e-6))
    w = w / w.sum(axis=1, keepdims=True)
    return idx, w


# ---------------------------------------------------------------------------
# persona labels
# ---------------------------------------------------------------------------

def persona_labels(labels: np.ndarray, uids: list[str], user_skill: pd.DataFrame,
                   users: pd.DataFrame, user_arch: pd.DataFrame,
                   tax: SkillTaxonomy, top_k: int = 3) -> pd.DataFrame:
    """Name each cluster from the skills most OVER-represented in it.

    Lift against the global rate, not raw frequency -- otherwise every cluster is
    named "Python, SQL, JavaScript".
    """
    lab = pd.Series(labels, index=uids, name="cluster_id")
    us = user_skill[user_skill["user_id"].isin(lab.index)].copy()
    us["cluster_id"] = us["user_id"].map(lab)

    global_rate = us.groupby("skill_id")["user_id"].nunique() / len(set(us["user_id"]))
    sizes = lab.value_counts()
    arch = user_arch.set_index("user_id").reindex(uids)
    yrs = users.set_index("user_id").reindex(uids)["years_code_pro"]

    rows = []
    for cid, grp in us.groupby("cluster_id"):
        n = sizes.get(cid, 1)
        rate = grp.groupby("skill_id")["user_id"].nunique() / n
        lift = (rate / global_rate.reindex(rate.index)).replace([np.inf], np.nan)
        lift = lift[rate > 0.25].dropna().sort_values(ascending=False)
        top = [tax.skills[s].canonical_name for s in lift.head(top_k).index]
        members = lab[lab == cid].index
        block = arch.loc[members, list(ARCHETYPE_DIMS)].dropna(how="all")
        a = (block.mean() if len(block)
             else pd.Series(0.5, index=list(ARCHETYPE_DIMS)))
        lean = ("startup-leaning" if a["risk_tolerance"] > 0.55 else
                "enterprise-leaning" if a["process_maturity"] > 0.6 else "balanced")
        yblock = yrs.loc[members].dropna()
        med = yblock.median() if len(yblock) else np.nan
        rows.append({
            "cluster_id": cid, "size": int(n),
            "top_skills": ", ".join(top) if top else "general",
            "lean": lean,
            "median_years": float(med) if pd.notna(med) else None,
            "persona_label": f"{lean} {', '.join(top[:2]) if top else 'generalist'}"
                             + (f" ~{med:.0f}y" if pd.notna(med) else ""),
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
