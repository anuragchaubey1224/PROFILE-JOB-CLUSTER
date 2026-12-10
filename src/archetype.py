"""
Latent ability, job bar, and the shared archetype space.

TWO THINGS ARE PRODUCED HERE

1. theta_u and b_j -- ONE scale for people and for jobs.

       IDF(s) = log(N_jobs / df(s))                 rarity over the job corpus

       b_j     = SUM over job skills   IDF(s) * importance  * must_have_boost
       theta_u = 0.85 * z(sqrt(years)) + 0.15 * z(education)

   The two sides are built differently on purpose: each keeps the signal its own
   data carries. A job's skills are stated requirements; a user's are survey
   checkboxes, so summing IDF over them counts boxes ticked (+0.974) rather than
   level (+0.078 against pay). Both are z-scored within their own population, so
   theta_u - b_j reads as seniority standing minus demandingness standing.

   IDF still joins the two sides in `skill_match`, where both genuinely are skills.

2. An 8-dimensional archetype vector, for users AND for jobs, on the same axes.
   This is what makes "suits early-stage startups" a dot product instead of a rule.

LEAKAGE -- read this before adding a feature
   A user's own `org_size` is the HELD-OUT LABEL used to validate the archetype.
   It must never be read here.

   A JOB's company size is a different thing: an attribute of the posting, and a
   legitimate feature. The asymmetry is deliberate, not an oversight -- predicting
   where a person works from their activity is the hypothesis under test; knowing
   how big a hiring company is requires no inference at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import ARCHETYPE_DIMS, EVIDENCE_WEIGHT, EvidenceSource, assert_no_leakage
from taxonomy import SkillTaxonomy

# Floor on a skill's idf so that a skill no employer demands still counts toward
# breadth, instead of dropping out of every weighted sum.
IDF_FLOOR = 0.05

# "Some college" on the 0-6 education ordinal -- the corpus median, used when the
# question is unanswered.
EDU_MEDIAN = 3

MUST_HAVE_BOOST = 1.35      # a blocking requirement sets a higher bar than a preference

# --- skill groupings used by the archetype formulas ------------------------
# Expressed as taxonomy parents so they follow the hierarchy rather than a
# hand-maintained list of product names.
GROUP_SYSTEMS = {"systems_language"}
GROUP_INFRA = {"container", "iac", "cloud_provider"}
GROUP_DATA = {"data_language", "analytics_db"}
GROUP_FRONTEND = {"frontend_framework", "meta_framework"}
GROUP_BACKEND = {"backend_framework"}
GROUP_QUALITY = {"testing", "code_quality", "observability"}

def skill_company_affinity(job_skill: pd.DataFrame, jobs: pd.DataFrame,
                           companies: pd.DataFrame, prior_n: int = 25) -> pd.Series:
    """Per-skill enterprise lean, learned from who is actually hiring for it.

    For every skill, take the size of the companies whose postings demand it. A skill
    asked for mostly by 20-person companies leans startup; one asked for by 11,000-person
    companies leans enterprise. Returned standardised: +ve enterprise, -ve startup.

    This is the cultural signal the archetype needs -- which stacks belong to small
    teams shipping fast, which to large long-lived codebases -- read off the market
    rather than hand-listed. Worth 0.0116 AUC over having no such term at all.

    Thin skills are shrunk toward the corpus mean: a skill seen in three postings
    proves nothing about company scale.

    NOT leakage: this reads a JOB's company size, an attribute of the posting. The
    held-out label is a USER's org_size, which is never touched.
    """
    ordinal = {"micro": 0, "small": 1, "medium": 2, "large": 3, "enterprise": 4}
    size = companies.set_index("company_id")["size_bucket"].map(ordinal)
    e = job_skill.merge(
        jobs[["job_id", "company_id"]].assign(sz=jobs["company_id"].map(size)),
        on="job_id")
    e = e[e["sz"].notna()]
    if e.empty:
        return pd.Series(dtype=float)
    agg = e.groupby("skill_id")["sz"].agg(["mean", "count"])
    mu = e["sz"].mean()
    shrunk = (agg["mean"] * agg["count"] + mu * prior_n) / (agg["count"] + prior_n)
    return (shrunk - shrunk.mean()) / (shrunk.std() or 1.0)


def _affinity(edges: pd.DataFrame, key: str, affinity: pd.Series,
              weight_col: str) -> pd.Series:
    """A row-set's own enterprise lean: its skills' scores, weighted, ranked to [0,1]."""
    e = edges.copy()
    e["e"] = e["skill_id"].map(affinity)
    e = e[e["e"].notna()]
    if e.empty:
        return pd.Series(dtype=float)
    num = (e["e"] * e[weight_col]).groupby(e[key]).sum()
    den = e[weight_col].groupby(e[key]).sum()
    return (num / den).rank(pct=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# THESE TWO ARE TRANSDUCTIVE, AND THAT IS THE MAIN THING STANDING BETWEEN THIS CODE
# AND PRODUCTION.
#
# Both read the whole population: _z needs its mean and sd, _unit needs every other
# row's position. So a user's theta and archetype are not properties of that user --
# they move when the corpus around them changes. Measured here, recomputing theta on
# half the corpus shifts the SAME user by 0.030 sd on average, which is small; the
# problem is the shape of the dependency, not today's magnitude. Two consequences:
#
#   * a new signup cannot be scored until the population statistics are recomputed
#   * yesterday's cluster assignments and today's are not strictly comparable
#
# The production form is to FIT these on a reference snapshot and then apply them:
# store (mean, sd) for each z-scored column and the rank -> quantile mapping for each
# unit-scaled one, refresh that snapshot on the clustering cadence, and transform new
# users through it. Nothing about the formulas changes; only where the constants come
# from. It is left as-is here because the whole corpus is rebuilt in one pass and the
# measured drift does not affect any reported number.
def _z(x: pd.Series) -> pd.Series:
    """Z-score, robust to a zero-variance column. Population statistic -- see above."""
    s = x.astype(float)
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0.0


def _unit(x) -> np.ndarray:
    """Squash to [0,1] by rank, so a single outlier cannot dominate an axis.

    Accepts a Series or an array and always returns a positional array -- callers
    align their inputs first, so ranking is positional by design.
    """
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rank(pct=True).fillna(0.5).to_numpy() if len(s) else np.array([])


def _parent_of(tax: SkillTaxonomy) -> dict[str, str]:
    return {sid: (s.parent_skill_id or "") for sid, s in tax.skills.items()}


def _group_mass(edges: pd.DataFrame, tax: SkillTaxonomy, key: str,
                parents: set[str], weight_col: str) -> pd.Series:
    """IDF-weighted share of an entity's skill mass sitting in a parent group."""
    p = _parent_of(tax)
    e = edges.copy()
    e["parent"] = e["skill_id"].map(p)
    e["w"] = e[weight_col]
    total = e.groupby(key)["w"].sum()
    inside = e[e["parent"].isin(parents)].groupby(key)["w"].sum()
    return (inside / total).reindex(total.index).fillna(0.0)


def _category_entropy(edges: pd.DataFrame, tax: SkillTaxonomy, key: str) -> pd.Series:
    """Shannon entropy over skill categories -- high means generalist."""
    cat = {sid: s.category for sid, s in tax.skills.items()}
    e = edges.copy()
    e["cat"] = e["skill_id"].map(cat)
    counts = e.groupby([key, "cat"]).size().unstack(fill_value=0)
    p = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(p * np.log(p.where(p > 0))).fillna(0).sum(axis=1)
    return ent / np.log(max(counts.shape[1], 2))


# ---------------------------------------------------------------------------
# theta / bar
# ---------------------------------------------------------------------------

def compute_theta(users: pd.DataFrame, user_skill: pd.DataFrame,
                  tax: SkillTaxonomy) -> pd.DataFrame:
    """Latent ability. Skill rarity is the backbone; experience and level adjust it."""
    us = user_skill.copy()
    us["idf"] = us["skill_id"].map(lambda s: tax.idf(s))
    us["ev_w"] = us["evidence"].map(
        lambda e: EVIDENCE_WEIGHT.get(EvidenceSource(e), 0.6))
    us["w"] = us["idf"] * us["proficiency"] * us["ev_w"]

    rarity = us.groupby("user_id")["w"].sum()
    out = pd.DataFrame({"user_id": users["user_id"]})
    out["skill_mass"] = out["user_id"].map(rarity).fillna(0.0)
    out["skill_coverage"] = out["user_id"].map(
        us.groupby("user_id")["skill_id"].nunique()).fillna(0).astype(int)

    # years: fall back to total coding years, then to 0 -- absent experience is the
    # conservative read, and 30 is where the survey's own tail stops being informative.
    yrs = users["years_code_pro"].fillna(users["years_code"]).fillna(0).clip(0, 30)
    # education: 3 on the 0-6 ordinal is "some college", the corpus median, so an
    # unanswered question neither helps nor hurts.
    edu = users["edu_level"].fillna(EDU_MEDIAN)

    # skill_mass is computed above (other callers use it) but is NOT in theta: on the
    # user side it correlates +0.974 with the number of skills ticked and only +0.078
    # with held-out pay, so it measures survey verbosity, not level. sqrt(years)
    # reaches +0.411. The job side keeps its skill mass -- see compute_bar.
    raw = 0.85 * _z(np.sqrt(yrs)) + 0.15 * _z(edu)
    out["theta"] = _z(raw)
    return out


def compute_bar(jobs: pd.DataFrame, job_skill: pd.DataFrame,
                companies: pd.DataFrame, tax: SkillTaxonomy) -> pd.DataFrame:
    """How demanding this posting is, in units of rare-skill requirement.

    A job's skills are stated requirements, and its min_years_exp has only 5 distinct
    values of which 30% are imputed -- so skill mass carries the bar here, which is
    the reverse of theta. Both are z-scored within their own population, so the gap
    theta_u - b_j compares seniority standing against demandingness standing.
    """
    js = job_skill.copy()
    js["idf"] = js["skill_id"].map(lambda s: tax.idf(s))
    js["w"] = js["idf"] * js["importance"] * np.where(
        js["is_must_have"], MUST_HAVE_BOOST, 1.0)

    rarity = js.groupby("job_id")["w"].sum()
    out = pd.DataFrame({"job_id": jobs["job_id"]})
    out["skill_mass"] = out["job_id"].map(rarity).fillna(0.0)
    # KNOWN LIMIT, measured and deliberately not patched.
    #
    # skill_mass conflates "this job asks for little" with "we extracted little from
    # this posting" -- the same failure theta had before skill_mass was dropped from it.
    # 25.6% of postings yield exactly 2 skills, and their seniority mix (66% senior) is
    # indistinguishable from the rest of the corpus (70%), so they are ordinary jobs
    # read badly, not easy ones. Their low mass gives them a low bar, and because the
    # reach gap routes low-bar jobs to low-theta users, that quarter of the corpus lands
    # on the users least able to judge it: a weak user's slate averages 2.28 extracted
    # skills per job against a corpus mean of 4.72.
    #
    # The obvious fix -- shrinking mass toward the corpus mean by evidence count, as
    # skill_company_affinity does -- was implemented and measured. At prior_n=4 it does
    # help (2.28 -> 2.59 skills per recommended job) but it breaks the per-tier offset
    # ordering that is this system's main result (beginner -0.199 vs average -0.228,
    # inverted) and costs pool_recall@20 0.904 -> 0.899. A weak user seeing slightly
    # thinner postings is a smaller harm than a beginner being shown harder jobs than
    # an average user, so the raw sum stays.
    #
    # The real fix is upstream: more skills extracted per posting. At 2 skills there is
    # not enough evidence to level a job, and no reweighting here can invent it.

    # 2 years is the corpus median minimum; a posting that omits it is treated as
    # an ordinary mid-level ask rather than as entry-level or senior.
    req_yrs = jobs["min_years_exp"].fillna(2).clip(0, 20)
    comp = pd.to_numeric(jobs["comp_min"], errors="coerce")
    comp_pct = comp.rank(pct=True).fillna(0.5)

    raw = (0.60 * _z(out["skill_mass"])
           + 0.25 * _z(np.sqrt(req_yrs))
           + 0.15 * _z(comp_pct))
    out["bar"] = _z(raw)
    return out


# ---------------------------------------------------------------------------
# archetype vectors
#
# ABOUT THE WEIGHTS BELOW -- ~45 numbers, and none of them is fitted.
#
# There is no label for "is this person a startup type", so these cannot be learned
# from this corpus; they are a stated hypothesis about what each axis means. Three
# things keep that honest rather than arbitrary:
#
#   1. Each axis's weights sum to 1 and every input is already in [0,1], so an axis
#      is a weighted average -- readable, and bounded without clipping.
#   2. The hypothesis is TESTED, not assumed. The 8 axes together predict held-out
#      OrgSize at AUC 0.714 against 0.50 chance, and no axis reads org_size.
#   3. Where a weight could be replaced by a measurement, it has been: the
#      startup/enterprise lean was a hand-written list of frameworks until
#      skill_company_affinity() learned it from the job corpus instead.
#
# What would replace them in production: OrgSize is a real label on the user side,
# so these are 8 logistic regressions waiting for a training set, not permanent
# constants. The ordering within an axis is the part worth defending; the exact
# 0.45-vs-0.40 is not, and should not be defended.
# ---------------------------------------------------------------------------

def user_archetypes(users: pd.DataFrame, user_skill: pd.DataFrame,
                    user_signal: pd.DataFrame, tax: SkillTaxonomy,
                    affinity: pd.Series | None = None) -> pd.DataFrame:
    """Project users into the 8 shared axes.

    Every input is behaviour or declared activity. `org_size` is absent by design
    -- it is the label this projection is tested against.
    """
    sig = user_signal.pivot_table(index="user_id", columns="signal_type",
                                  values="value", aggfunc="first")
    sig = sig.reindex(users["user_id"]).fillna(0.0)
    assert_no_leakage(list(sig.columns))

    us = user_skill.copy()
    # Floor at 0.05: a skill no employer demands has idf 0, which would erase the
    # row entirely. The floor keeps it in the group/entropy sums at low weight,
    # because "knows a thing the market ignores" is still information about breadth.
    us["w"] = us["skill_id"].map(lambda s: max(tax.idf(s), IDF_FLOOR))

    idx = users["user_id"]
    g = lambda parents: _group_mass(us, tax, "user_id", parents, "w").reindex(idx).fillna(0)
    ent = _category_entropy(us, tax, "user_id").reindex(idx).fillna(0)
    # enterprise lean in [0,1]; 0.5 when a profile has no scored skill
    ent_lean = (_affinity(us, "user_id", affinity, "w").reindex(idx).fillna(0.5)
                if affinity is not None else pd.Series(0.5, index=idx))
    startup_lean = 1.0 - ent_lean

    hobby = sig["hobby_years_gap"].clip(0, 15) / 15
    yrs_pro = sig["years_pro"].clip(0, 25) / 25
    edu = (sig["edu_ordinal"] / 6).clip(0, 1)

    a = pd.DataFrame(index=idx)
    # Shipping end-to-end: coded long before being paid to, works independently,
    # and leans on indie/modern tooling.
    a["builder_0to1"] = _unit(0.35 * hobby + 0.30 * sig["is_independent"]
                              + 0.20 * startup_lean + 0.15 * g(GROUP_BACKEND | GROUP_FRONTEND))
    a["algorithmic_depth"] = _unit(0.60 * g(GROUP_SYSTEMS) + 0.25 * edu + 0.15 * hobby)
    a["systems_scale"] = _unit(0.70 * g(GROUP_INFRA) + 0.30 * yrs_pro)
    a["research_depth"] = _unit(0.55 * edu + 0.45 * g(GROUP_DATA))
    a["product_sense"] = _unit(0.45 * g(GROUP_FRONTEND) + 0.30 * sig["is_manager"]
                               + 0.25 * sig["codes_primarily"])
    a["process_maturity"] = _unit(0.40 * yrs_pro + 0.25 * sig["is_senior_ic"]
                                  + 0.20 * ent_lean + 0.15 * g(GROUP_QUALITY))
    a["risk_tolerance"] = _unit(0.45 * sig["is_independent"] + 0.25 * sig["is_remote"]
                                + 0.20 * startup_lean + 0.10 * hobby)
    a["generalist_breadth"] = _unit(ent)
    return a.reset_index().rename(columns={"index": "user_id"})[["user_id", *ARCHETYPE_DIMS]]


def job_archetypes(jobs: pd.DataFrame, job_skill: pd.DataFrame,
                   companies: pd.DataFrame, tax: SkillTaxonomy) -> pd.DataFrame:
    """Project jobs into the SAME 8 axes.

    Company size IS used here -- it is an observable property of the posting, not
    a held-out label. See the module docstring on the asymmetry.
    """
    from schema import OrgSizeBucket

    js = job_skill.copy()
    js["w"] = js["skill_id"].map(lambda s: max(tax.idf(s), IDF_FLOOR)) * js["importance"]

    size_ord = (jobs.merge(companies[["company_id", "size_bucket"]],
                           on="company_id", how="left")["size_bucket"]
                .map(lambda b: OrgSizeBucket(b).ordinal if isinstance(b, str) else np.nan))
    size_ord.index = jobs.index
    # 2.5 of 5 is the midpoint: a posting with no company size attached lands
    # neutral on both axes rather than being guessed small or large.
    small = (1 - (size_ord.fillna(2.5) / 5)).clip(0, 1)     # 1.0 = smallest company
    large = (size_ord.fillna(2.5) / 5).clip(0, 1)           # 1.0 = largest company

    sen = jobs["seniority"].map({"intern": 0, "junior": 1, "mid": 2,
                                 "senior": 3, "staff": 4, "principal": 5}).fillna(2) / 5

    idx = jobs["job_id"]
    g = lambda parents: _group_mass(js, tax, "job_id", parents, "w").reindex(idx).fillna(0)
    ent = _category_entropy(js, tax, "job_id").reindex(idx).fillna(0)
    aff = skill_company_affinity(job_skill, jobs, companies)
    ent_lean = _affinity(js, "job_id", aff, "w").reindex(idx).fillna(0.5)
    startup_lean = 1.0 - ent_lean

    # Every component below is already aligned to `idx` (the jobs order), so the
    # arrays can be combined positionally.
    small_v, large_v, sen_v, ent_v = (small.to_numpy(), large.to_numpy(),
                                      sen.to_numpy(), ent.to_numpy())
    ent_lean_v, startup_lean_v = ent_lean.to_numpy(), startup_lean.to_numpy()
    a = pd.DataFrame(index=idx)
    a["builder_0to1"] = _unit(0.45 * small_v + 0.30 * startup_lean_v
                              + 0.25 * ent_v)
    a["algorithmic_depth"] = _unit(0.55 * g(GROUP_SYSTEMS).to_numpy() + 0.25 * large_v
                                   + 0.20 * sen_v)
    a["systems_scale"] = _unit(0.65 * g(GROUP_INFRA).to_numpy() + 0.35 * large_v)
    a["research_depth"] = _unit(0.70 * g(GROUP_DATA).to_numpy() + 0.30 * sen_v)
    a["product_sense"] = _unit(0.60 * g(GROUP_FRONTEND).to_numpy() + 0.40 * small_v)
    a["process_maturity"] = _unit(0.45 * large_v + 0.30 * ent_lean_v
                                  + 0.25 * g(GROUP_QUALITY).to_numpy())
    a["risk_tolerance"] = _unit(0.60 * small_v + 0.40 * startup_lean_v)
    a["generalist_breadth"] = _unit(ent_v)
    return a.reset_index()[["job_id", *ARCHETYPE_DIMS]]
