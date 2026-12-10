"""
Evaluation against REAL, held-out labels.


  WHAT                                   LABEL           SOURCE
  archetype predicts company-type fit    OrgSize         survey, held out
  clusters are semantically real         Role            survey, held out
  theta tracks real seniority            comp, WorkExp   survey, held out
  clustering does not cost quality       pool_recall     computed
  slates land slightly above the user    calibration     computed

A negative result is reported, not hidden. If builder-style signals do NOT predict
where somebody works, that is a real finding about the hypothesis and is more
informative than a confirmation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             roc_auc_score)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from schema import ARCHETYPE_DIMS, EVAL_ONLY_FIELDS, OrgSizeBucket, assert_no_leakage

SMALL_ORG = {OrgSizeBucket.SOLO.value, OrgSizeBucket.MICRO.value,
             OrgSizeBucket.SMALL.value}
LARGE_ORG = {OrgSizeBucket.LARGE.value, OrgSizeBucket.ENTERPRISE.value}


# ---------------------------------------------------------------------------
# 1. does the archetype predict company type?
# ---------------------------------------------------------------------------

def archetype_vs_orgsize(users: pd.DataFrame, user_arch: pd.DataFrame,
                         user_vec: pd.DataFrame, seed: int = 42) -> dict:
    """Hold out OrgSize, predict small-company vs large-company from the archetype.

    This is the test of the central hypothesis. The classifier is deliberately a
    plain logistic regression: the question is whether the SIGNAL exists, not how
    well a model can be made to fit.
    """
    df = (users[["user_id", "org_size"]]
          .merge(user_arch, on="user_id")
          .merge(user_vec[["user_id", "theta"]], on="user_id"))
    df = df[df["org_size"].isin(SMALL_ORG | LARGE_ORG)].dropna(
        subset=list(ARCHETYPE_DIMS) + ["theta"])
    if len(df) < 200:
        return {"error": "too few labelled users", "n": len(df)}

    y = df["org_size"].isin(SMALL_ORG).astype(int).values   # 1 = small company
    feats = list(ARCHETYPE_DIMS) + ["theta"]
    assert_no_leakage(feats)                                # must not contain org_size
    X = df[feats].values

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, random_state=seed))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, proba)

    clf.fit(X, y)
    coefs = pd.Series(clf[-1].coef_[0], index=feats).sort_values(key=abs,
                                                                 ascending=False)
    return {
        "n": int(len(df)), "positive_rate": float(y.mean()),
        "auc": float(auc), "baseline_auc": 0.5,
        "lift_over_chance": float(auc - 0.5),
        "coefficients": coefs.round(3).to_dict(),
        "top_signal": coefs.index[0],
        "direction": "positive coefficient => predicts SMALL company",
    }


# ---------------------------------------------------------------------------
# 2. are the clusters semantically real?
# ---------------------------------------------------------------------------

def clusters_vs_role(labels: np.ndarray, uids: list[str],
                     users: pd.DataFrame, method: str = "") -> dict:
    """Compare cluster assignment to the held-out Role field.

    AMI is adjusted for chance, so a large number of clusters cannot inflate it --
    which matters here, since the two-level design produces many small clusters.
    """
    lab = pd.Series(labels, index=uids, name="cluster")
    roles = users.set_index("user_id")["dev_type"].reindex(lab.index)
    ok = roles.notna()
    if ok.sum() < 100:
        return {"error": "too few labelled users"}
    return {
        "method": method,
        "n": int(ok.sum()),
        "n_clusters": int(pd.Series(labels).nunique()),
        "n_roles": int(roles[ok].nunique()),
        "ami": round(float(adjusted_mutual_info_score(roles[ok], lab[ok])), 4),
        "ari": round(float(adjusted_rand_score(roles[ok], lab[ok])), 4),
    }


# ---------------------------------------------------------------------------
# 3. does theta track real seniority?
# ---------------------------------------------------------------------------

def theta_sanity(users: pd.DataFrame, user_vec: pd.DataFrame) -> dict:
    """Correlate theta with two outside measures -- only ONE of which is held out.

    `comp_total` appears nowhere in theta: that is the real check.
    `years_code_pro` carries weight 0.85 inside theta, so correlating the two measures
    the formula rather than the world. It is reported, flagged `held_out: False`.
    """
    df = users[["user_id", "comp_total", "years_code_pro"]].merge(
        user_vec[["user_id", "theta"]], on="user_id")
    out = {}
    for col, label, held_out in [("comp_total", "compensation", True),
                                 ("years_code_pro", "professional years", False)]:
        d = df[[col, "theta"]].dropna()
        d = d[d[col] > 0]
        if len(d) > 100:
            out[label] = {
                "n": int(len(d)),
                "spearman": round(float(d["theta"].corr(d[col], method="spearman")), 4),
                "held_out": held_out,
                "note": "" if held_out else "INPUT to theta (weight 0.85) -- circular",
            }
    return out


# ---------------------------------------------------------------------------
# 4. is the slate calibrated slightly above each user?
# ---------------------------------------------------------------------------

def calibration_table(scorer, user_ids: list[str], k: int = 20) -> pd.DataFrame:
    """mean(b_j over the slate) - theta_u, reported per user tier.

    The test is ORDERING, not level:

        offset(beginner) < offset(average) < offset(strong)

    i.e. stronger candidates are shown proportionally more stretch. An absolute
    target cannot work: band quotas reserve 15-40% of every slate for safe roles,
    which pulls the mean negative however the scorer is tuned. The band mix is
    reported alongside, since that is the policy being enforced.
    """
    rows = []
    for uid in user_ids:
        sc = scorer.score(uid)
        slate = scorer.build_slate(uid, sc, k=k)
        if slate.empty:
            continue
        theta = scorer.theta[scorer.ui[uid]]
        bars = np.array([scorer.bar[scorer.ji[j]] for j in slate["job_id"]])
        rows.append({
            "user_id": uid, "tier": scorer.user_tier(uid), "theta": theta,
            "mean_bar": bars.mean(), "offset": bars.mean() - theta,
            "n_slate": len(slate),
            **{f"band_{b}": int((slate["band"] == b).sum())
               for b in ("safe", "target", "stretch")},
            "pct_at_or_above": float((slate["reach_gap"] <= 0.3).mean()),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    agg = df.groupby("tier").agg(
        users=("user_id", "size"), mean_theta=("theta", "mean"),
        mean_bar_of_recs=("mean_bar", "mean"), offset=("offset", "mean"),
        safe=("band_safe", "mean"), target=("band_target", "mean"),
        stretch=("band_stretch", "mean"),
        pct_at_or_above=("pct_at_or_above", "mean")).round(3)
    order = [t for t in ["beginner", "average", "strong"] if t in agg.index]
    agg = agg.loc[order]
    offs = agg["offset"].tolist()
    agg["monotonic_ok"] = [True] + [offs[i] > offs[i - 1] for i in range(1, len(offs))]
    return agg


# ---------------------------------------------------------------------------
# 5. clustered vs exhaustive -- the ablation
# ---------------------------------------------------------------------------

def clustered_vs_exhaustive(scorer, user_ids: list[str], pools, uid_to_clusters,
                            k: int = 20) -> dict:
    """Does restricting to the pool change what the user actually sees?

    Rank-biased overlap would be stricter; plain overlap plus the score ratio is
    enough to show whether the approximation is lossy in practice.
    """
    overlaps, ratios = [], []
    for uid in user_ids:
        full = scorer.score(uid)
        top_full = full.nlargest(k, "reciprocal")
        cids = uid_to_clusters.get(uid, [])
        pool_ids = set()
        for c in cids:
            p = pools.get(c)
            if p is not None:
                pool_ids.update(p.tolist())
        if not pool_ids:
            continue
        sub = full[full["job_id"].isin(pool_ids)]
        top_pool = sub.nlargest(k, "reciprocal")
        overlaps.append(len(set(top_full["job_id"]) & set(top_pool["job_id"])) / k)
        if top_full["reciprocal"].sum() > 0:
            ratios.append(top_pool["reciprocal"].sum() / top_full["reciprocal"].sum())
    return {
        "n_users": len(overlaps),
        f"top{k}_overlap": round(float(np.mean(overlaps)), 4) if overlaps else None,
        "score_retained": round(float(np.mean(ratios)), 4) if ratios else None,
    }


# ---------------------------------------------------------------------------
# reporting helper
# ---------------------------------------------------------------------------

def leakage_selftest() -> str:
    """Demonstrate that the guard actually fires; printed in the notebook."""
    try:
        assert_no_leakage(list(ARCHETYPE_DIMS) + ["theta", "org_size"])
        return "FAILED: leakage guard did not fire"
    except ValueError as e:
        return f"guard fired correctly: {e}"
