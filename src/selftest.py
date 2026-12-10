"""Invariant checks over the built artefacts.

    python3 src/selftest.py

Not a unit-test suite — these are the properties the design *claims*, checked against
the data actually on disk. Each one fails loudly if a refactor breaks the claim, which
is the useful thing to have when the claims are what you are defending.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import archetype as A
from schema import ARCHETYPE_DIMS, EVAL_ONLY_FIELDS, assert_no_leakage
from scoring import Scorer, shape_gap, ScoringWeights
from taxonomy import SkillTaxonomy

PROC = Path("data/processed")
OK, BAD = "\033[32m✓\033[0m", "\033[31m✗\033[0m"
failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {OK if cond else BAD} {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def main() -> None:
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

    print("\nschema")
    check("leakage guard rejects an eval-only field",
          _raises(lambda: assert_no_leakage(["theta", "org_size"])))
    check("leakage guard passes a clean feature set",
          not _raises(lambda: assert_no_leakage(list(ARCHETYPE_DIMS) + ["theta"])))
    check("eval-only fields are the three held-out labels",
          EVAL_ONLY_FIELDS == {"org_size", "dev_type", "comp_total"})

    print("\nreferential integrity")
    check("every user_skill points at a real user",
          d["user_skill"]["user_id"].isin(set(d["users"]["user_id"])).all())
    check("every job_skill points at a real job",
          d["job_skill"]["job_id"].isin(set(d["jobs"]["job_id"])).all())
    check("every skill id is in the taxonomy",
          set(d["job_skill"]["skill_id"]) <= set(tax.skills))
    jc = d["jobs"]["company_id"]
    known = set(d["companies"]["company_id"])
    orphan = int((jc.notna() & ~jc.isin(known)).sum())
    check("every non-null company_id resolves", orphan == 0, f"{orphan} orphans")
    # 65 postings (0.7%) carry no company at all in the source data. They are kept:
    # dropping them would silently bias the corpus, and the archetype axes that need
    # company size fall back to the neutral 0.5 for them.
    check("jobs with no company stay under 2%",
          jc.isna().mean() < 0.02, f"{jc.isna().sum()} jobs ({jc.isna().mean():.1%})")

    print("\nshared scale (requirement 1: the two sides must be comparable)")
    # ddof=0: these are population statistics over the whole corpus, not a sample
    check("theta and bar are both standardised",
          abs(uv["theta"].mean()) < 1e-9 and abs(uv["theta"].std(ddof=0) - 1) < 1e-9
          and abs(jv["bar"].mean()) < 1e-9 and abs(jv["bar"].std(ddof=0) - 1) < 1e-9,
          f"theta sd={uv['theta'].std(ddof=0):.8f}  bar sd={jv['bar'].std(ddof=0):.8f}")
    check("users and jobs carry the SAME 8 archetype axes",
          list(ua.columns[1:]) == list(ja.columns[1:]) == list(ARCHETYPE_DIMS))
    check("archetype values are in [0,1]",
          ua[list(ARCHETYPE_DIMS)].to_numpy().min() >= 0
          and ua[list(ARCHETYPE_DIMS)].to_numpy().max() <= 1)

    print("\nscoring")
    w = ScoringWeights()
    check("harmonic mean collapses when either side is weak",
          _harm(0.9, 0.1) < _harm(0.5, 0.5) < _harm(0.9, 0.9),
          f"{_harm(0.9,0.1):.3f} < {_harm(0.5,0.5):.3f} < {_harm(0.9,0.9):.3f}")
    check("employer term peaks at gap_sweet, not at the maximum gap",
          shape_gap(w.gap_sweet, w.gap_sweet, w.overqual_penalty)
          > shape_gap(4.0, w.gap_sweet, w.overqual_penalty))
    uid = d["users"]["user_id"].iloc[5]
    res = sc.score(uid)
    check("scores are bounded in [0,1]",
          res["reciprocal"].min() >= 0 and res["reciprocal"].max() <= 1)
    check("every job is scored exactly once",
          len(res) == len(d["jobs"]) and res["job_id"].is_unique)
    # An empty slate must come back as an empty FRAME, not an exception. Feeding
    # build_slate a scored set with nothing inside the band window used to raise
    # KeyError('reciprocal'), because pd.DataFrame([]) carries no columns.
    try:
        empty = sc.build_slate(uid, res.iloc[0:0].copy(), k=20)
        ok = empty.empty and "reciprocal" in empty.columns
        detail = f"{len(empty)} rows, {len(empty.columns)} columns"
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    check("an unfillable slate returns an empty frame, not an exception", ok, detail)
    check("theta has no runaway tail (an unfillable slate is reachable past +1.5)",
          float(np.abs(sc.theta).max()) < 5.0, f"max |theta| = {np.abs(sc.theta).max():.2f}")

    print("\ntiering is emergent in the RANKING (slate composition uses tier on purpose)")
    src = "\n".join((Path("src") / f).read_text()
                    for f in ["archetype.py", "clustering.py", "pools.py"])
    scoring_src = (Path("src") / "scoring.py").read_text()
    # score_profile is the ranking function; it must not consult the tier at all.
    fn = scoring_src[scoring_src.index("def score_profile"):]
    fn = fn[:fn.index("\n    def ", 10)] if "\n    def " in fn[10:] else fn
    check("score_profile never mentions tier", "tier" not in fn)
    bad = [ln.strip() for ln in src.splitlines()
           if ln.strip().startswith("if ") and "tier" in ln and "==" in ln]
    check("no tier branch outside scoring/slate assembly", not bad, str(bad[:2]))

    rng = np.random.default_rng(42)
    sample = list(rng.choice(d["users"]["user_id"].to_numpy(), 60, replace=False))
    by_tier: dict[str, list[float]] = {}
    for u in sample:
        top = sc.score(u).nlargest(20, "reciprocal")       # build_slate NOT called
        by_tier.setdefault(sc.user_tier(u), []).append(
            float(np.mean([sc.bar[sc.ji[j]] for j in top["job_id"]])))
    order = [t for t in ("beginner", "average", "strong") if t in by_tier]
    means = [float(np.mean(by_tier[t])) for t in order]
    check("bar of the RAW top-20 rises with tier",
          all(means[i] > means[i - 1] for i in range(1, len(means))),
          " -> ".join(f"{t}:{m:+.2f}" for t, m in zip(order, means)))

    print("\nclustering")
    cm = pd.read_parquet(PROC / "cluster_membership.parquet")
    cen = np.load(PROC / "centroids.npy")
    sizes = cm["cluster_id"].value_counts()
    check("every user has exactly one cluster",
          len(cm) == len(d["users"]) and cm["user_id"].is_unique)
    check("one centroid per cluster", len(cen) == cm["cluster_id"].nunique(),
          f"{len(cen)} centroids, {cm['cluster_id'].nunique()} clusters")
    check("no singleton clusters", sizes.min() > 1, f"min size {sizes.min()}")
    check("no cluster holds more than 5% of users",
          sizes.max() / sizes.sum() < 0.05, f"largest {sizes.max()/sizes.sum():.1%}")

    print("\ncluster profile is itself a query (this is what makes K passes work)")
    members = cm[cm.cluster_id == int(sizes.index[0])]["user_id"].tolist()
    prof = sc.cluster_profile(members)
    pool = sc.score_cluster(prof)
    check("a centroid scores against the whole corpus", len(pool) == len(d["jobs"]))
    check("pool scores are bounded", 0 <= pool["reciprocal"].min()
          and pool["reciprocal"].max() <= 1)

    print()
    if failures:
        print(f"\033[31m{len(failures)} check(s) FAILED:\033[0m "
              + "; ".join(failures))
        sys.exit(1)
    print("\033[32mall checks passed\033[0m")


def _harm(a: float, b: float) -> float:
    return 2 * a * b / (a + b)


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except Exception:
        return True


if __name__ == "__main__":
    main()
