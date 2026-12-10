"""
Reciprocal scoring and slate construction.

WHY NOT JUST RANK BY SIMILARITY
  Cosine similarity is one-sided and uncalibrated. It recommends the roles a
  beginner most wants and will never get, because a broad description at a
  well-known company matches almost everyone.

THE SCORE
      cand_pref(u,j)   how much the candidate should want it
      emp_pref(u,j)    ~ P(shortlist | apply)
      R(u,j) = harmonic_mean(cand_pref, emp_pref)

  The harmonic mean is dominated by its smaller term, so one weak side collapses
  the score. That is the entire tiering mechanism. Measured over 30 users from the
  weakest decile: against the 50 most demanding roles in the corpus the mean
  reciprocal is < 0.001, against 50 roles at their own level it is 0.440 (sd 0.088).
  There is no branch anywhere on "user level" -- the behaviour is continuous and
  emerges from the combination rule.

PARTIAL CREDIT
  Skill coverage is computed through a sparse sibling-expansion matrix, so a Vue
  developer is not a hard zero for a React role; they inherit `sibling_credit`
  through the shared `frontend_framework` parent.

WHAT IS A RULE AND WHAT IS A MODEL
  Eligibility is a hard rule. Fit and attainability are parametric. Slate
  composition (safe / target / stretch proportions) is an explicit rule, because
  how aspirational the product should be is a product decision that must be
  tunable without retraining.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from schema import ARCHETYPE_DIMS
from taxonomy import SkillTaxonomy

# --- reach bands, in standard deviations of (theta_u - b_j) ---------------
# The safe band is bounded ABOVE as well as below. A role 3 sd beneath someone's
# level is not a safe recommendation, it is a wasted impression -- and it signals
# that the product has misread them. Unbounded, it also dragged the mean
# calibration offset to -0.48 sd regardless of any scoring change.
BAND_EDGES = {"too_easy": 1.5, "safe": 0.5, "target": -0.3, "stretch": -1.0}

BAND_QUOTAS = {                      # tier -> share of the slate per band
    "beginner": {"safe": 0.40, "target": 0.50, "stretch": 0.10},
    "average":  {"safe": 0.25, "target": 0.55, "stretch": 0.20},
    "strong":   {"safe": 0.15, "target": 0.50, "stretch": 0.35},
}


# Experience fit: half-widths in YEARS, so the shape is interpretable rather than
# tuned. Short of the stated minimum is penalised harder than over it.
EXP_SHORT_YEARS = 2.5
EXP_OVER_YEARS = 5.0

# Preference term. Neutral when the user states nothing, so it cannot skew a rank it
# has no information about.
PREF_NEUTRAL = 0.5
PREF_MATCH = 0.9
PREF_MISMATCH = 0.35


@dataclass
class ScoringWeights:
    """Priors, not fitted values -- there are no interaction labels for this corpus.

    Every number below is a judgement. What is NOT a judgement is their effect, which
    was measured over 40 users x 9,523 jobs and is worth knowing before defending any
    of them:

        component            sd    corr with final rank   note
        skill_match        0.322          +0.54
        must_have_coverage 0.355          --              corr 0.875 with skill_match
        experience_fit     0.426          +0.14           31% of pairs sit at 1.0
        archetype_fit      0.210          +0.24
        preference_fit     0.141          +0.02           3 distinct values; near-inert

    Two of these are weak by construction rather than by weight. `must_have_coverage`
    restates `skill_match` because 89% of extracted job skills are flagged must-have,
    so beta_musthave -- the largest coefficient here -- is partly paying twice for the
    same evidence. `preference_fit` has only remote/not to read in this corpus, so it
    cannot separate anything; with real stated preferences it would.

    Fitting these needs impressions and outcomes, and nothing else changes when it
    happens: the feature pipeline is identical, only these numbers are replaced.
    """
    # candidate side
    w_skill: float = 0.40
    w_archetype: float = 0.25
    w_experience: float = 0.20
    w_preference: float = 0.15
    # employer side (logit terms)
    alpha_gap: float = 1.60          # on the SHAPED gap, not the raw one
    beta_musthave: float = 2.40      # on must-have coverage
    gamma_archetype: float = 1.00
    bias: float = -1.70
    # P(shortlist) saturates past a comfortable margin and then FALLS -- far
    # over-qualified candidates get screened out. Without this the harmonic mean
    # rewards ever-easier jobs and the slate drifts below the user's level.
    gap_sweet: float = 0.30          # comfortably clearing the bar
    overqual_penalty: float = 0.85   # slope once far past it
    # A fraction cannot tell a thin match from a substantial one: matching both
    # things a thin job asks for scores 1.0, same as matching all eight of a harder
    # one. Blending in absolute matched mass removes that lean toward thin jobs.
    mass_weight: float = 0.30
    # misc
    sibling_credit: float = 0.60
    hard_drop_gap: float = -1.0      # below this the job is out of reach


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def shape_gap(gap, sweet: float, penalty: float):
    """Employer-side view of theta_u - b_j.

    Rises up to `sweet` (clearing the bar helps), then turns DOWN (being far
    over-qualified reduces the chance of being shortlisted, which matches how
    hiring actually behaves). Keeping this one-line and explicit means the
    behaviour is tunable and inspectable rather than buried in a fitted weight.
    """
    gap = np.asarray(gap, dtype=float)
    return np.minimum(gap, sweet) - penalty * np.clip(gap - sweet, 0, None)


class Scorer:
    """Matrix-backed scorer. Built once, queried per user."""

    def __init__(self, tax: SkillTaxonomy, users: pd.DataFrame, jobs: pd.DataFrame,
                 user_skill: pd.DataFrame, job_skill: pd.DataFrame,
                 user_vec: pd.DataFrame, job_vec: pd.DataFrame,
                 user_arch: pd.DataFrame, job_arch: pd.DataFrame,
                 weights: ScoringWeights | None = None):
        self.tax = tax
        self.w = weights or ScoringWeights()

        self.skill_ids = sorted(tax.skills)
        self.si = {s: i for i, s in enumerate(self.skill_ids)}
        self.uids = users["user_id"].tolist()
        self.jids = jobs["job_id"].tolist()
        self.ui = {u: i for i, u in enumerate(self.uids)}
        self.ji = {j: i for i, j in enumerate(self.jids)}

        self.idf = np.array([max(tax.idf(s), 0.0) for s in self.skill_ids])

        self.U = self._user_matrix(user_skill)
        self.Jw, self.Jm = self._job_matrices(job_skill)
        self.P = self._sibling_matrix()
        self.Ux = self._expand(self.U)          # user skills + partial credit

        self.theta = user_vec.set_index("user_id")["theta"].reindex(self.uids).fillna(0).values
        self.bar = job_vec.set_index("job_id")["bar"].reindex(self.jids).fillna(0).values
        # reference scale for "a substantial requirement list", from the corpus itself
        _mass = np.asarray(self.Jw.sum(axis=1)).ravel()
        self.median_mass = float(np.median(_mass[_mass > 0])) if (_mass > 0).any() else 1.0
        self.UA = self._arch(user_arch, "user_id", self.uids)
        self.JA = self._arch(job_arch, "job_id", self.jids)

        self.u_years = (users.set_index("user_id")["years_code_pro"]
                        .reindex(self.uids).fillna(3).clip(0, 30).values)
        self.j_min = (jobs.set_index("job_id")["min_years_exp"]
                      .reindex(self.jids).fillna(2).clip(0, 25).values)
        self.j_max = (jobs.set_index("job_id")["max_years_exp"]
                      .reindex(self.jids).fillna(12).clip(0, 40).values)
        self.u_remote = (users.set_index("user_id")["remote_pref"]
                         .reindex(self.uids).fillna("").values)
        self.j_remote = (jobs.set_index("job_id")["remote_type"]
                         .reindex(self.jids).fillna("").values)
        self.j_company = (jobs.set_index("job_id")["company_id"]
                          .reindex(self.jids).fillna("").values)
        self.j_family = (jobs.set_index("job_id")["title_family"]
                         .reindex(self.jids).fillna("").values)

    # -- matrix construction -------------------------------------------------

    def _user_matrix(self, user_skill: pd.DataFrame) -> sparse.csr_matrix:
        d = user_skill[user_skill["user_id"].isin(self.ui)
                       & user_skill["skill_id"].isin(self.si)]
        r = d["user_id"].map(self.ui).values
        c = d["skill_id"].map(self.si).values
        v = np.ones(len(d))
        return sparse.csr_matrix((v, (r, c)), shape=(len(self.uids), len(self.skill_ids)))

    def _job_matrices(self, job_skill: pd.DataFrame):
        d = job_skill[job_skill["job_id"].isin(self.ji)
                      & job_skill["skill_id"].isin(self.si)]
        r = d["job_id"].map(self.ji).values
        c = d["skill_id"].map(self.si).values
        idfv = self.idf[c]
        shape = (len(self.jids), len(self.skill_ids))
        Jw = sparse.csr_matrix((idfv * d["importance"].values, (r, c)), shape=shape)
        mh = d["is_must_have"].astype(bool).values
        Jm = sparse.csr_matrix((idfv * mh, (r, c)), shape=shape)
        return Jw, Jm

    def _sibling_matrix(self) -> sparse.csr_matrix:
        """P[i,j] = 1 if same skill, sibling_credit if same taxonomy parent."""
        n = len(self.skill_ids)
        rows, cols, vals = list(range(n)), list(range(n)), [1.0] * n
        by_parent: dict[str, list[int]] = {}
        for sid, i in self.si.items():
            p = self.tax.skills[sid].parent_skill_id
            if p:
                by_parent.setdefault(p, []).append(i)
        for members in by_parent.values():
            for i in members:
                for j in members:
                    if i != j:
                        rows.append(i); cols.append(j); vals.append(self.w.sibling_credit)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))

    def _expand(self, U: sparse.csr_matrix) -> sparse.csr_matrix:
        X = (U @ self.P).tocsr()
        X.data = np.minimum(X.data, 1.0)        # credit never exceeds "has the skill"
        return X

    @staticmethod
    def _arch(df: pd.DataFrame, key: str, order: list[str]) -> np.ndarray:
        a = df.set_index(key).reindex(order)[list(ARCHETYPE_DIMS)].fillna(0.5).values
        return a - 0.5                          # centre, so cosine carries direction

    # -- scoring -------------------------------------------------------------

    def score(self, user_id: str, job_ids: list[str] | None = None) -> pd.DataFrame:
        """Score one user against a candidate set. Returns every component, so a
        recommendation can always be explained."""
        ui = self.ui[user_id]
        return self.score_profile(
            self.Ux[ui], self.theta[ui], self.UA[ui], self.u_years[ui],
            self.u_remote[ui], job_ids)

    def cluster_profile(self, user_ids: list[str]) -> dict:
        """Collapse a set of users into ONE queryable profile.

        This is what makes per-cluster recommendation work: the centroid is itself
        a query, so building a candidate pool costs K scoring passes instead of N.
        """
        rows = [self.ui[u] for u in user_ids if u in self.ui]
        if not rows:
            raise ValueError("no known users in cluster")
        sub = self.Ux[rows]
        mean_vec = sparse.csr_matrix(sub.mean(axis=0))
        mean_vec.data = np.minimum(mean_vec.data * 1.0, 1.0)
        return {
            "skill_vec": mean_vec,
            "theta": float(self.theta[rows].mean()),
            "arch": self.UA[rows].mean(axis=0),
            "years": float(np.mean(self.u_years[rows])),
            "remote": "",
            "n_members": len(rows),
        }

    def score_cluster(self, profile: dict, job_ids: list[str] | None = None) -> pd.DataFrame:
        return self.score_profile(profile["skill_vec"], profile["theta"],
                                  profile["arch"], profile["years"],
                                  profile["remote"], job_ids)

    def score_profile(self, uvec, theta_u: float, ua: np.ndarray, years: float,
                      remote: str, job_ids: list[str] | None = None) -> pd.DataFrame:
        """Core scorer. Works for a real user or for a cluster centroid alike."""
        jj = (np.array([self.ji[j] for j in job_ids]) if job_ids is not None
              else np.arange(len(self.jids)))
        Jw, Jm = self.Jw[jj], self.Jm[jj]

        got_w = np.asarray(Jw.multiply(uvec).sum(axis=1)).ravel()
        tot_w = np.asarray(Jw.sum(axis=1)).ravel()
        frac = np.divide(got_w, tot_w, out=np.zeros_like(got_w), where=tot_w > 0)
        # fraction of what was asked for, plus how much was actually matched
        depth = np.minimum(got_w / self.median_mass, 1.0) if self.median_mass > 0 else frac
        skill_match = (1 - self.w.mass_weight) * frac + self.w.mass_weight * depth

        got_m = np.asarray(Jm.multiply(uvec).sum(axis=1)).ravel()
        tot_m = np.asarray(Jm.sum(axis=1)).ravel()
        must_cov = np.divide(got_m, tot_m, out=np.ones_like(got_m), where=tot_m > 0)

        ja = self.JA[jj]
        denom = (np.linalg.norm(ua) * np.linalg.norm(ja, axis=1))
        cos = np.divide(ja @ ua, denom, out=np.zeros(len(jj)), where=denom > 0)
        arch_fit = (cos + 1.0) / 2.0

        y = years
        lo, hi = self.j_min[jj], self.j_max[jj]
        below = np.clip(lo - y, 0, None)
        above = np.clip(y - hi, 0, None)
        # Asymmetric on purpose, and the widths are years, not free parameters:
        # 2.5 below the stated minimum is roughly one promotion cycle short, which
        # employers do screen on; 5.0 above it is tolerated far more readily, since
        # being senior for a role is rarely disqualifying on its own.
        exp_fit = np.exp(-0.5 * ((below / EXP_SHORT_YEARS) ** 2
                                 + (above / EXP_OVER_YEARS) ** 2))

        # 0.5 means "no stated preference", so the term is neutral and the other
        # three decide the rank. The corpus only records remote/not, so this is the
        # only preference that can be expressed here -- see ScoringWeights.
        pref = np.full(len(jj), PREF_NEUTRAL)
        if remote == "remote":
            pref = np.where(self.j_remote[jj] == "remote", PREF_MATCH, PREF_MISMATCH)

        gap = theta_u - self.bar[jj]

        cand = (self.w.w_skill * skill_match + self.w.w_archetype * arch_fit
                + self.w.w_experience * exp_fit + self.w.w_preference * pref)
        shaped = shape_gap(gap, self.w.gap_sweet, self.w.overqual_penalty)
        emp = _sigmoid(self.w.alpha_gap * shaped + self.w.beta_musthave * must_cov
                       + self.w.gamma_archetype * (arch_fit - 0.5) + self.w.bias)

        denom2 = cand + emp
        recip = np.divide(2 * cand * emp, denom2, out=np.zeros_like(cand), where=denom2 > 0)

        return pd.DataFrame({
            "job_id": [self.jids[i] for i in jj],
            "skill_match": skill_match, "must_have_coverage": must_cov,
            "archetype_fit": arch_fit, "experience_fit": exp_fit,
            "preference_fit": pref, "reach_gap": gap,
            "cand_pref": cand, "emp_pref": emp, "reciprocal": recip,
            "band": [band_of(g) for g in gap],
            "company_id": self.j_company[jj], "title_family": self.j_family[jj],
        })

    # -- slate ---------------------------------------------------------------

    def build_slate(self, user_id: str, scored: pd.DataFrame, k: int = 20,
                    tier: str | None = None, max_per_company: int = 2) -> pd.DataFrame:
        """Assemble the final list as a portfolio across reach bands."""
        tier = tier or self.user_tier(user_id)
        quotas = BAND_QUOTAS[tier]
        pool = scored[(scored["reach_gap"] >= self.w.hard_drop_gap)
                      & (scored["reach_gap"] <= BAND_EDGES["too_easy"])].copy()
        pool = pool.sort_values("reciprocal", ascending=False)

        picked, per_company = [], {}
        for band, share in quotas.items():
            want = max(1, round(k * share))
            for _, row in pool[pool["band"] == band].iterrows():
                if want <= 0:
                    break
                c = row["company_id"]
                if per_company.get(c, 0) >= max_per_company:
                    continue
                picked.append(row)
                per_company[c] = per_company.get(c, 0) + 1
                want -= 1

        # top up from anything remaining if a band could not be filled
        if len(picked) < k:
            have = {r["job_id"] for r in picked}
            for _, row in pool.iterrows():
                if len(picked) >= k:
                    break
                if row["job_id"] in have:
                    continue
                c = row["company_id"]
                if per_company.get(c, 0) >= max_per_company:
                    continue
                picked.append(row)
                per_company[c] = per_company.get(c, 0) + 1

        if not picked:
            # No job fell inside [hard_drop_gap, too_easy]. pd.DataFrame([]) has no
            # columns at all, so sorting it used to raise KeyError('reciprocal') --
            # and callers that already guard with `if slate.empty` never got the
            # chance, because the crash came first. Return the right SHAPE instead.
            #
            # Reachable whenever a user's theta clears every job's bar by more than
            # BAND_EDGES["too_easy"]. That is not hypothetical: theta's earlier
            # formulation summed IDF over a survey checkbox grid, which has a long
            # right tail, and z-scoring left six users (0.04%) as high as +11.4 sd,
            # for whom every posting was too easy. theta no longer has that tail
            #, but an empty slate must not depend on that.
            return scored.iloc[0:0].copy()

        out = pd.DataFrame(picked).head(k)
        return out.sort_values("reciprocal", ascending=False).reset_index(drop=True)

    def user_tier(self, user_id: str) -> str:
        t = self.theta[self.ui[user_id]]
        return "beginner" if t < -0.5 else ("strong" if t > 0.5 else "average")

    def explain(self, user_id: str, row: pd.Series) -> str:
        bits = [f"{row['skill_match']:.0%} skill match"]
        if row["must_have_coverage"] >= 0.8:
            bits.append("meets the must-haves")
        bits.append(f"{row['archetype_fit']:.0%} working-style fit")
        g = row["reach_gap"]
        bits.append("comfortable fit" if g > 0.5 else
                    "a stretch" if g < -0.3 else "slightly above your level")
        return " | ".join(bits)


def band_of(gap: float) -> str:
    if gap > BAND_EDGES["too_easy"]:
        return "too_easy"
    if gap > BAND_EDGES["safe"]:
        return "safe"
    if gap >= BAND_EDGES["target"]:
        return "target"
    if gap >= BAND_EDGES["stretch"]:
        return "stretch"
    return "out_of_reach"
