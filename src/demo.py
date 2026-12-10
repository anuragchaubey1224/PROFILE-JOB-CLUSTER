"""Live demo: ask the engine for recommendations and see why it chose them.

    python3 src/demo.py                 # one user per tier, side by side
    python3 src/demo.py --tier strong   # a single tier, in detail
    python3 src/demo.py --user <id>     # a specific user
    python3 src/demo.py --cluster       # what per-cluster serving actually returns

Everything below is read from the artefacts the pipeline wrote; nothing is recomputed
except the scoring itself, which takes about 7 ms per user.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import archetype as A
from scoring import Scorer
from taxonomy import SkillTaxonomy

PROC = Path("data/processed")
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def load() -> tuple[Scorer, dict]:
    tax = SkillTaxonomy.load(PROC / "taxonomy.json")
    d = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in
         ["users", "user_skill", "user_signal", "jobs", "job_skill", "companies"]}
    uv = A.compute_theta(d["users"], d["user_skill"], tax)
    jv = A.compute_bar(d["jobs"], d["job_skill"], d["companies"], tax)
    aff = A.skill_company_affinity(d["job_skill"], d["jobs"], d["companies"])
    ua = A.user_archetypes(d["users"], d["user_skill"], d["user_signal"], tax, aff)
    ja = A.job_archetypes(d["jobs"], d["job_skill"], d["companies"], tax)
    sc = Scorer(tax, d["users"], d["jobs"], d["user_skill"], d["job_skill"],
                uv, jv, ua, ja)
    d["_jobidx"] = build_job_index(d)
    return sc, d


def build_job_index(d: dict) -> dict[str, str]:
    """job_id -> 'Title — Company (family)'. Built once; the demo prints a lot."""
    comp = d["companies"].set_index("company_id")["name"].to_dict()
    out = {}
    for jid, traw, fam, cid in d["jobs"][
            ["job_id", "title_raw", "title_family", "company_id"]].itertuples(index=False):
        t = str(traw or jid).strip()
        t = (t[:42] + "…") if len(t) > 43 else t
        c = str(comp.get(cid, "") or "").strip()
        c = (c[:20] + "…") if len(c) > 21 else c
        out[jid] = f"{t:<44}{c:<22}{DIM}{fam}{RESET}"
    return out


def show_user(sc: Scorer, d: dict, uid: str, k: int = 8) -> None:
    tier = sc.user_tier(uid)
    theta = sc.theta[sc.ui[uid]]
    skills = (d["user_skill"][d["user_skill"].user_id == uid]["skill_id"]
              .map(lambda s: sc.tax.skills[s].canonical_name).tolist())
    yrs = sc.u_years[sc.ui[uid]]

    print(f"\n{BOLD}{tier.upper()}{RESET}  {DIM}{uid}{RESET}")
    print(f"  θ = {theta:+.2f} sd   ·   {yrs:.0f} years   ·   {len(skills)} skills")
    print(f"  {DIM}{', '.join(sorted(skills)[:10])}"
          f"{'…' if len(skills) > 10 else ''}{RESET}")

    t0 = time.perf_counter()
    scored = sc.score(uid)
    slate = sc.build_slate(uid, scored, k=k)
    ms = (time.perf_counter() - t0) * 1000
    print(f"  {DIM}scored against {len(scored):,} jobs in {ms:.0f} ms{RESET}\n")

    jx = d["_jobidx"]
    print(f"  {'band':<9}{'score':>6}{'gap':>7}{'skill':>7}  {'title':<44}{'company':<22}family")
    print(f"  {DIM}{'-' * 104}{RESET}")
    for _, r in slate.iterrows():
        print(f"  {r['band']:<9}{r['reciprocal']:>6.3f}{r['reach_gap']:>+7.2f}"
              f"{r['skill_match']:>7.0%}  {jx.get(r['job_id'], r['job_id'])}")

    mix = slate["band"].value_counts().to_dict()
    bars = np.array([sc.bar[sc.ji[j]] for j in slate["job_id"]])
    print(f"\n  mix: {mix}")
    print(f"  mean bar of this slate = {bars.mean():+.2f}  "
          f"(user is at {theta:+.2f}, offset {bars.mean() - theta:+.2f})")


def compare_tiers(sc: Scorer, d: dict, k: int = 6, seed: int = 11) -> None:
    """The point: the RANKING is never told which tier the user is in."""
    rng = np.random.default_rng(seed)
    pool = list(rng.choice(d["users"]["user_id"].to_numpy(), 3000, replace=False))
    # pick one reasonably-documented user per tier, so the slates are worth reading
    n_skills = d["user_skill"].groupby("user_id").size()
    picked: dict[str, str] = {}
    for u in pool:
        if n_skills.get(u, 0) < 6:
            continue
        picked.setdefault(sc.user_tier(u), u)
        if len(picked) == 3:
            break
    for tier in ("beginner", "average", "strong"):
        if tier in picked:
            show_user(sc, d, picked[tier], k=k)

    print(f"\n{BOLD}What is emergent, and what is policy{RESET}")
    print("The harmonic mean is dominated by whichever side is smaller, so a job you")
    print("cannot get and a job you would not want both score near zero. That alone")
    print("tiers the ranking -- below, build_slate is NOT called and the tier is never")
    print("read, yet the bar of each user's raw top-20 still rises with it:\n")

    rng2 = np.random.default_rng(42)
    sample = list(rng2.choice(d["users"]["user_id"].to_numpy(), 150, replace=False))
    rows = []
    for u in sample:
        top = sc.score(u).nlargest(20, "reciprocal")
        rows.append({"tier": sc.user_tier(u),
                     "theta": sc.theta[sc.ui[u]],
                     "bar": np.mean([sc.bar[sc.ji[j]] for j in top["job_id"]])})
    g = pd.DataFrame(rows).groupby("tier").agg(
        users=("theta", "size"), mean_theta=("theta", "mean"),
        bar_of_raw_top20=("bar", "mean")).round(3)
    order = [t for t in ("beginner", "average", "strong") if t in g.index]
    print(g.loc[order].to_string())

    print(f"\n{DIM}What DOES read the tier is slate composition: BAND_QUOTAS[tier] sets")
    print(f"how many safe / target / stretch slots each tier gets. That is a deliberate")
    print(f"policy table, kept separate from the prediction.{RESET}")


def cluster_demo(sc: Scorer, d: dict, k: int = 8) -> None:
    """What per-cluster serving actually returns -- requirement 2, end to end."""
    cm = pd.read_parquet(PROC / "cluster_membership.parquet")
    sizes = cm["cluster_id"].value_counts()
    cid = int(sizes.index[0])
    members = cm[cm.cluster_id == cid]["user_id"].tolist()

    print(f"\n{BOLD}CLUSTER {cid}{RESET}  ·  {len(members):,} users")
    t0 = time.perf_counter()
    prof = sc.cluster_profile(members)
    pool_scores = sc.score_cluster(prof)
    pool = pool_scores.nlargest(500, "reciprocal")["job_id"].tolist()
    build_ms = (time.perf_counter() - t0) * 1000
    print(f"  pool of {len(pool)} jobs built in {build_ms:.0f} ms  "
          f"{DIM}(once for all {len(members):,} members){RESET}")
    print(f"  centroid θ = {prof['theta']:+.2f}\n")

    print(f"  {DIM}Each member is then re-ranked against that pool -- same engine,")
    print(f"  but {len(pool)} candidates instead of {len(sc.jids):,}.{RESET}\n")
    for uid in members[:2]:
        t0 = time.perf_counter()
        sub = sc.score(uid, job_ids=pool)
        slate = sc.build_slate(uid, sub, k=4)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  {sc.user_tier(uid):<9} θ={sc.theta[sc.ui[uid]]:+.2f}  "
              f"{DIM}re-ranked in {ms:.1f} ms{RESET}")
        for _, r in slate.iterrows():
            print(f"      {r['band']:<9}{r['reciprocal']:>6.3f}  "
                  f"{d['_jobidx'].get(r['job_id'], r['job_id'])}")
        print()
    print(f"{BOLD}That is the whole mechanism.{RESET} One pool build amortised over")
    print(f"{len(members):,} users, then a cheap personal pass so no two members get")
    print("the same list. The cluster is a cache key, not a recommendation.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["beginner", "average", "strong"])
    ap.add_argument("--user")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("-k", type=int, default=8)
    args = ap.parse_args()

    print(f"{DIM}loading…{RESET}", end="\r")
    sc, d = load()
    print(f"{len(d['users']):,} users · {len(d['jobs']):,} jobs · "
          f"{len(sc.tax)} skills            ")

    if args.cluster:
        cluster_demo(sc, d, args.k)
    elif args.user:
        show_user(sc, d, args.user, args.k)
    elif args.tier:
        cand = [u for u in d["users"]["user_id"].head(4000)
                if sc.user_tier(u) == args.tier]
        show_user(sc, d, cand[0], args.k)
    else:
        compare_tiers(sc, d, args.k)


if __name__ == "__main__":
    main()
