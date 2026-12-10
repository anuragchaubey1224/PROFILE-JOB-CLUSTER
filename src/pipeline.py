"""End-to-end run: canonical data -> vectors -> clusters -> pools -> results.

    python3 src/pipeline.py              # full
    python3 src/pipeline.py --fast       # smaller sweep, fewer eval users

Writes every table to results/ so the notebook only has to display them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import archetype as A
import clustering as C
import evaluate as E
import pools as P
from scoring import Scorer
from taxonomy import SkillTaxonomy

PROC = Path("data/processed")
RES = Path("results")
SEED = 42


def _load():
    tax = SkillTaxonomy.load(PROC / "taxonomy.json")
    d = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in
         ["users", "user_skill", "user_signal", "jobs", "job_skill", "companies"]}
    return tax, d


def run(fast: bool = False, job_space: bool = False) -> dict:
    t_start = time.time()
    RES.mkdir(exist_ok=True)
    tax, d = _load()
    users, user_skill, user_signal = d["users"], d["user_skill"], d["user_signal"]
    jobs, job_skill, companies = d["jobs"], d["job_skill"], d["companies"]
    print(f"[pipe] {len(users):,} users | {len(jobs):,} jobs | {len(tax)} skills")

    # ---- 1. latent scales and archetypes --------------------------------
    print("\n[pipe] 1/6 theta, bar, archetypes")
    user_vec = A.compute_theta(users, user_skill, tax)
    job_vec = A.compute_bar(jobs, job_skill, companies, tax)
    affinity = A.skill_company_affinity(job_skill, jobs, companies)
    user_arch = A.user_archetypes(users, user_skill, user_signal, tax, affinity)
    job_arch = A.job_archetypes(jobs, job_skill, companies, tax)
    print(f"       theta: mean {user_vec['theta'].mean():.3f} sd {user_vec['theta'].std():.3f}"
          f" | bar: mean {job_vec['bar'].mean():.3f} sd {job_vec['bar'].std():.3f}")

    # ---- 2. scorer -------------------------------------------------------
    print("\n[pipe] 2/6 scorer")
    sc = Scorer(tax, users, jobs, user_skill, job_skill,
                user_vec, job_vec, user_arch, job_arch)
    print(f"       user-skill matrix {sc.U.shape}, nnz {sc.U.nnz:,} | "
          f"sibling matrix nnz {sc.P.nnz:,}")

    # ---- 3. L0 graph communities ----------------------------------------
    print("\n[pipe] 3/6 L0 graph communities")
    gb = C.build_tripartite(user_skill, job_skill, tax)
    t0 = time.time()
    l0 = C.leiden_l0(gb, resolution=1.0, seed=SEED)
    leiden_s = time.time() - t0
    t0 = time.time()
    l0_louv = C.louvain_l0(gb, seed=SEED)
    louvain_s = time.time() - t0

    conn_leiden = C.connectivity_report(gb, l0)
    conn_louv = C.connectivity_report(gb, l0_louv)
    algo_cmp = pd.DataFrame([
        {"method": "Leiden", "communities": conn_leiden["communities"],
         "disconnected": conn_leiden["disconnected"],
         "disconnected_pct": round(conn_leiden["disconnected_pct"], 4),
         "largest_share": round(conn_leiden["largest_share"], 4),
         "seconds": round(leiden_s, 1)},
        {"method": "Louvain", "communities": conn_louv["communities"],
         "disconnected": conn_louv["disconnected"],
         "disconnected_pct": round(conn_louv["disconnected_pct"], 4),
         "largest_share": round(conn_louv["largest_share"], 4),
         "seconds": round(louvain_s, 1)},
    ])
    print(algo_cmp.to_string(index=False))

    uids_all = users["user_id"].tolist()
    l0_users = l0.reindex(uids_all)

    # ---- 4. L1 micro-clusters -------------------------------------------
    print("\n[pipe] 4/6 L1 micro-clusters")
    js = C.build_job_space(sc, users["user_id"].tolist()) if job_space else None
    X, uids, _svd = C.user_features(users, user_skill, user_arch, user_vec, tax,
                                    job_space=js)
    labels, centroids, meta = C.level1_kmeans(X, uids, l0_users, target_k=200,
                                              seed=SEED)
    personas = C.persona_labels(labels, uids, user_skill, users, user_arch, tax)

    cl_leiden = E.clusters_vs_role(l0_users.reindex(uids).fillna(-1).astype(int).values,
                                   uids, users, "Leiden L0")
    cl_louv = E.clusters_vs_role(l0_louv.reindex(uids).fillna(-1).astype(int).values,
                                 uids, users, "Louvain L0")
    cl_l1 = E.clusters_vs_role(labels, uids, users, "Leiden L0 + KMeans L1")
    km_only = C.level1_kmeans(X, uids, pd.Series(0, index=uids), target_k=200,
                              seed=SEED, verbose=False)[0]   # same X: fair comparison
    cl_km = E.clusters_vs_role(km_only, uids, users, "KMeans only (flat)")
    cluster_quality = pd.DataFrame([cl_leiden, cl_louv, cl_l1, cl_km])
    print(cluster_quality.to_string(index=False))

    # ---- 5. pools and the K sweep ---------------------------------------
    print("\n[pipe] 5/6 pools and K sweep")
    rng = np.random.default_rng(SEED)
    n_eval = 60 if fast else 150
    eval_users = list(rng.choice(uids, size=min(n_eval, len(uids)), replace=False))
    k_values = (50, 200, 800) if fast else (50, 100, 200, 400, 800)
    sweep = P.sweep_k(sc, X, uids, l0_users, eval_users,
                      k_values=k_values, nprobe_values=(1, 2, 3))

    size_sweep = P.sweep_pool_size(sc, labels, uids, eval_users, X, centroids)
    pools = P.build_pools(sc, labels, uids)
    idx, _ = C.soft_assign(X[[uids.index(u) for u in eval_users]], centroids, p=3)
    u2c = {u: idx[i].tolist() for i, u in enumerate(eval_users)}
    ablation = E.clustered_vs_exhaustive(sc, eval_users, pools, u2c)
    print(f"       ablation: {ablation}")

    # ---- 6. evaluation ---------------------------------------------------
    print("\n[pipe] 6/6 evaluation against held-out labels")
    org = E.archetype_vs_orgsize(users, user_arch, user_vec, seed=SEED)
    theta_s = E.theta_sanity(users, user_vec)
    # Calibration gets its OWN, larger sample. It shares nothing with the K sweep
    # except the seed, and it needs the size for a measured reason: the per-tier
    # offsets differ by ~0.044 between beginner and average, while a beginner's
    # offset has sd 0.159. At 50 users per tier that gap is two standard errors,
    # and the monotonicity check came out true in only 387 of 400 resamples --
    # so roughly one pipeline run in thirty would report a false regression.
    # 200 per tier puts the same gap at four standard errors. The sweep stays at
    # 150 because its cost is per-user exhaustive scoring; this is not.
    n_calib = 120 if fast else 600
    calib_users = list(np.random.default_rng(SEED + 1).choice(
        uids, size=min(n_calib, len(uids)), replace=False))
    calib = E.calibration_table(sc, calib_users, k=20)
    print(f"       OrgSize AUC {org.get('auc', float('nan')):.4f} "
          f"(baseline 0.5, n={org.get('n')})")
    print(f"       theta sanity: {theta_s}")
    print("\n" + calib.to_string())

    cost = P.cost_model(1_000_000, 1_000_000, 2_000)
    lat = P.latency_budget()

    # ---- save ------------------------------------------------------------
    sweep.to_csv(RES / "pool_recall_sweep.csv", index=False)
    size_sweep.to_csv(RES / "pool_size_sweep.csv", index=False)
    algo_cmp.to_csv(RES / "algo_comparison.csv", index=False)
    cluster_quality.to_csv(RES / "cluster_quality.csv", index=False)
    calib.to_csv(RES / "calibration_by_tier.csv")
    personas.to_csv(RES / "personas.csv", index=False)
    cost.to_csv(RES / "cost_model.csv", index=False)
    lat.to_csv(RES / "latency_budget.csv", index=False)
    user_vec.to_parquet(PROC / "user_vector.parquet", index=False)
    job_vec.to_parquet(PROC / "job_vector.parquet", index=False)
    user_arch.to_parquet(PROC / "user_archetype.parquet", index=False)
    job_arch.to_parquet(PROC / "job_archetype.parquet", index=False)
    pd.DataFrame({"user_id": uids, "cluster_id": labels,
                  "l0": l0_users.reindex(uids).values}).to_parquet(
        PROC / "cluster_membership.parquet", index=False)
    np.save(PROC / "centroids.npy", centroids)
    json.dump({"orgsize": org, "theta_sanity": theta_s, "ablation": ablation,
               "runtime_s": round(time.time() - t_start, 1)},
              open(RES / "metrics.json", "w"), indent=1, default=str)

    print(f"\n[pipe] done in {time.time() - t_start:.0f}s -> results/")
    return {"sweep": sweep, "size_sweep": size_sweep, "algo": algo_cmp, "quality": cluster_quality,
            "calibration": calib, "orgsize": org, "personas": personas}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--job-space", action="store_true", dest="job_space",
                    help="add job-space features to the clustering: +0.069 pool recall, "
                         "at the cost of one exhaustive scoring pass per user")
    args = ap.parse_args()
    run(args.fast, args.job_space)
