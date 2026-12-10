"""
Ingestion: two differently-shaped sources -> one canonical layer.

This module is where the schema earns its keep. A survey row and a job posting
share no columns, no vocabulary and no units. After ingestion they share all three.

  Stack Overflow survey  ->  user_profile, user_skill, user_signal
  LinkedIn postings      ->  company, job, job_skill

THE ALIGNMENT THAT MATTERS
  Company scale arrives as a free-text bucket on the user side ("20 to 99 employees")
  and as an opaque integer code on the job side (1..7). Both are mapped onto ONE
  OrgSizeBucket scale, so "this person works at a startup" and "this job is at a
  startup" become the same measurement. The integer code's meaning was recovered
  empirically by joining employee_counts.csv.

LEAKAGE
  org_size, dev_type and comp_total are loaded but marked evaluation-only. Feature
  code must route through schema.assert_no_leakage().
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from schema import OrgSizeBucket, SeniorityLevel, SourceSystem, EvidenceSource
from taxonomy import SURVEY_SKILL_COLUMNS, SkillTaxonomy

# ---------------------------------------------------------------------------
# Value maps -- every one of these was read off the real data, not assumed
# ---------------------------------------------------------------------------

ORG_SIZE_MAP = {
    "Just me - I am a freelancer, sole proprietor, etc.": OrgSizeBucket.SOLO,
    "Less than 20 employees": OrgSizeBucket.MICRO,
    "20 to 99 employees": OrgSizeBucket.SMALL,
    "100 to 499 employees": OrgSizeBucket.MEDIUM,
    "500 to 999 employees": OrgSizeBucket.LARGE,
    "1,000 to 4,999 employees": OrgSizeBucket.LARGE,
    "5,000 to 9,999 employees": OrgSizeBucket.ENTERPRISE,
    "10,000 or more employees": OrgSizeBucket.ENTERPRISE,
    # "I don't know" deliberately unmapped -> NaN -> excluded from evaluation
}

# LinkedIn company_size codes, calibrated against employee_counts.csv medians:
#   1 -> 22   2 -> 80   3 -> 233   4 -> 495   5 -> 1,297   6 -> 4,217   7 -> 11,017
COMPANY_SIZE_CODE_MAP = {
    1: OrgSizeBucket.MICRO, 2: OrgSizeBucket.SMALL, 3: OrgSizeBucket.MEDIUM,
    4: OrgSizeBucket.MEDIUM, 5: OrgSizeBucket.LARGE, 6: OrgSizeBucket.LARGE,
    7: OrgSizeBucket.ENTERPRISE,
}

EXPERIENCE_LEVEL_MAP = {
    "Internship": SeniorityLevel.INTERN,
    "Entry level": SeniorityLevel.JUNIOR,
    "Associate": SeniorityLevel.MID,
    "Mid-Senior level": SeniorityLevel.SENIOR,
    "Director": SeniorityLevel.STAFF,
    "Executive": SeniorityLevel.PRINCIPAL,
}

# Typical years-of-experience window implied by a seniority level. Used for the
# experience-fit term; the corpus carries no explicit min/max years.
SENIORITY_YEARS = {
    SeniorityLevel.INTERN: (0, 1), SeniorityLevel.JUNIOR: (0, 3),
    SeniorityLevel.MID: (2, 6), SeniorityLevel.SENIOR: (5, 12),
    SeniorityLevel.STAFF: (8, 20), SeniorityLevel.PRINCIPAL: (10, 30),
}

EDUCATION_ORDINAL = {
    "Primary/elementary school": 0,
    "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)": 1,
    "Some college/university study without earning a degree": 2,
    "Associate degree (A.A., A.S., etc.)": 3,
    "Bachelor's degree (B.A., B.S., B.Eng., etc.)": 4,
    "Master's degree (M.A., M.S., M.Eng., MBA, etc.)": 5,
    "Professional degree (JD, MD, Ph.D, Ed.D, etc.)": 6,
}

# Title -> job family. Order matters: the first match wins, so the most specific
# patterns come first.
TITLE_FAMILY_RULES: list[tuple[str, str]] = [
    (r"\b(?:machine learning|ml engineer|ai engineer|deep learning|nlp|computer vision|applied scientist|research scientist)\b", "ml"),
    (r"\b(?:data engineer|etl|data pipeline|analytics engineer)\b", "data_eng"),
    (r"\b(?:data scientist|data analyst|business intelligence|bi developer)\b", "data_sci"),
    (r"\b(?:devops|sre|site reliability|platform engineer|infrastructure engineer|cloud engineer|systems engineer)\b", "infra"),
    (r"\b(?:security engineer|cyber ?security|infosec|appsec|penetration)\b", "security"),
    (r"\b(?:qa|quality assurance|test engineer|sdet|automation engineer)\b", "qa"),
    (r"\b(?:ios|android|mobile) (?:developer|engineer)\b|\bmobile\b", "mobile"),
    (r"\b(?:embedded|firmware)\b", "embedded"),
    (r"\bfull ?stack\b", "fullstack"),
    (r"\b(?:front ?end|frontend|ui engineer|web developer)\b", "frontend"),
    (r"\b(?:back ?end|backend|api engineer|server)\b", "backend"),
    (r"\b(?:software|sde|swe|developer|engineer|programmer|architect)\b", "software_general"),
]
_TITLE_FAMILY_RE = [(re.compile(p, re.I), fam) for p, fam in TITLE_FAMILY_RULES]

# Fallback when the title is uninformative ("Software Engineer", "Senior
# Developer"). Decided by which taxonomy PARENT GROUP holds the most IDF-weighted
# skill mass, rather than by a fixed list of product names -- a list goes stale the
# moment the vocabulary changes, and an earlier version of this map silently did
# nothing because it named skills ("pytorch", "tensorflow") that this vocabulary
# does not contain.
FAMILY_BY_PARENT_GROUP: dict[str, set[str]] = {
    "infra":     {"container", "iac", "cloud_provider", "paas"},
    "frontend":  {"frontend_framework", "meta_framework", "markup"},
    "backend":   {"backend_framework"},
    "data_sci":  {"data_language", "analytics_db"},
    "mobile":    {"mobile_language"},
    "qa":        {"testing", "code_quality"},
    "embedded":  {"systems_language"},
}
FAMILY_MIN_SHARE = 0.34          # the winning group must hold at least this share

# Markers that open a "nice to have" section. Skills mentioned after the earliest
# such marker are treated as preferred rather than required.
SOFT_SECTION_RE = re.compile(
    r"\b(?:nice[- ]to[- ]have|preferred qualifications?|preferred skills?|bonus points?|"
    r"a plus|pluses|desired (?:skills?|qualifications?)|would be a plus|"
    r"nice if|additionally desired)\b", re.I)


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

# The survey reports usage without depth, so every claim from it is worth the same.
# Not 1.0: a self-reported "I have worked with X" is weaker than verified evidence,
# and leaving headroom is what lets a stronger source outrank it later.
SURVEY_PROFICIENCY = 0.7


def _survey_year(path: str) -> int:
    """Read the year off the corpus rather than hardcoding it.

    The survey asks about CURRENT usage, so every claim is last-used in the survey's
    own year. Taking that from the filename keeps a 2027 corpus from being silently
    labelled 2026; the file's mtime is the fallback.
    """
    m = re.search(r"(20\d{2})", Path(path).name)
    if m:
        return int(m.group(1))
    return datetime.fromtimestamp(Path(path).stat().st_mtime).year


def ingest_users(survey_csv: str, tax: SkillTaxonomy, sample: int | None = None):
    """Survey -> (user_profile, user_skill, user_signal)."""
    keep = (["ResponseId", "OrgSize", "Role", "YearsCode", "WorkExp", "Education",
             "Employment", "WorkSetting", "ICorPM", "Country", "Industry",
             "CodeMain", "ConvertedCompYearly"] + list(SURVEY_SKILL_COLUMNS))
    df = pd.read_csv(survey_csv, low_memory=False, usecols=keep, nrows=sample)

    # --- skills -----------------------------------------------------------
    skill_rows = []
    for col in SURVEY_SKILL_COLUMNS:
        s = df[["ResponseId", col]].dropna()
        for rid, raw in zip(s["ResponseId"], s[col]):
            for name in str(raw).split(";"):
                sid = tax.normalize(name.strip())
                if sid:
                    skill_rows.append((f"so_{rid}", sid))
    user_skill = pd.DataFrame(skill_rows, columns=["user_id", "skill_id"]).drop_duplicates()
    # Every edge from this source carries the SAME three values, and that is the
    # honest state of this corpus rather than a simplification: the survey asks
    # "which have you worked with", with no depth, no recency and one evidence kind.
    # They are written per edge anyway, because the schema's point is that these are
    # properties of a CLAIM, not of a user -- a GitHub-verified Python claim and a
    # stale self-declared Kubernetes claim differ here, and nowhere else. Until a
    # second source exists, proficiency and evidence are constants that cancel out of
    # every normalised quantity downstream.
    user_skill["proficiency"] = SURVEY_PROFICIENCY
    user_skill["evidence"] = EvidenceSource.SURVEY_DECLARED.value
    user_skill["last_used_year"] = _survey_year(survey_csv)

    # --- profile ----------------------------------------------------------
    years_code = pd.to_numeric(df["YearsCode"], errors="coerce")
    work_exp = pd.to_numeric(df["WorkExp"], errors="coerce")
    icpm = df["ICorPM"].fillna("")

    users = pd.DataFrame({
        "user_id": "so_" + df["ResponseId"].astype(str),
        "source": SourceSystem.SO_SURVEY.value,
        "years_code": years_code,
        "years_code_pro": work_exp,
        "seniority": [_user_seniority(w, i) for w, i in zip(work_exp, icpm)],
        "edu_level": df["Education"].map(EDUCATION_ORDINAL),
        "country": df["Country"],
        "remote_pref": df["WorkSetting"].map(_remote_from_setting),
        "employment_type": df["Employment"],
        "learn_code": df["CodeMain"],
        # ---- EVAL ONLY (held out; never a feature) ----
        "org_size": df["OrgSize"].map(ORG_SIZE_MAP).map(lambda b: b.value if pd.notna(b) else None),
        "dev_type": df["Role"],
        "comp_total": pd.to_numeric(df["ConvertedCompYearly"], errors="coerce"),
    })

    n_skills = user_skill.groupby("user_id").size()
    users["n_skills"] = users["user_id"].map(n_skills).fillna(0).astype(int)
    users["profile_completeness"] = (
        users[["years_code", "years_code_pro", "edu_level", "country"]].notna().mean(axis=1) * 0.5
        + (users["n_skills"].clip(0, 10) / 10) * 0.5
    ).round(3)

    # --- signals (the archetype evidence; org_size is NOT among them) ------
    hobby_gap = (years_code - work_exp).clip(lower=0)
    sig = pd.DataFrame({
        "user_id": users["user_id"],
        "hobby_years_gap": hobby_gap,            # coded long before being paid for it
        "years_code": years_code,
        "years_pro": work_exp,
        "edu_ordinal": users["edu_level"],
        "is_independent": df["Employment"].str.contains(
            "Independent contractor|freelancer|self-employed", na=False).astype(float),
        "is_student": df["Employment"].str.contains("Student", na=False).astype(float),
        "is_manager": icpm.str.contains("People manager|Both people manager").astype(float),
        "is_senior_ic": icpm.str.contains("senior or staff-level").astype(float),
        "is_remote": df["WorkSetting"].fillna("").str.contains("Remote").astype(float),
        "codes_primarily": df["CodeMain"].fillna("").str.contains("primary part").astype(float),
    })
    user_signal = sig.melt(id_vars="user_id", var_name="signal_type", value_name="value").dropna()
    user_signal["source"] = SourceSystem.SO_SURVEY.value

    users = users[users["n_skills"] > 0].reset_index(drop=True)
    user_skill = user_skill[user_skill["user_id"].isin(set(users["user_id"]))]
    user_signal = user_signal[user_signal["user_id"].isin(set(users["user_id"]))]
    return users, user_skill, user_signal


def _user_seniority(work_exp: float, icpm: str) -> str | None:
    if pd.isna(work_exp):
        return None
    if "senior or staff-level" in icpm and work_exp >= 10:
        return SeniorityLevel.STAFF.value
    if work_exp < 1:
        return SeniorityLevel.INTERN.value
    if work_exp < 3:
        return SeniorityLevel.JUNIOR.value
    if work_exp < 6:
        return SeniorityLevel.MID.value
    if work_exp < 12:
        return SeniorityLevel.SENIOR.value
    return SeniorityLevel.STAFF.value


def _remote_from_setting(v) -> str | None:
    if not isinstance(v, str):
        return None
    if v.startswith("Remote"):
        return "remote"
    if v.startswith("In-person"):
        return "onsite"
    return "hybrid"


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def ingest_jobs(postings_csv: str, companies_csv: str, emp_counts_csv: str,
                job_skills_parquet: str, tax: SkillTaxonomy):
    """LinkedIn -> (job, job_skill, company). Only technical postings are kept."""
    js = pd.read_parquet(job_skills_parquet)
    tech_ids = set(js["job_id"].unique())

    post = pd.read_csv(postings_csv, low_memory=False, usecols=[
        "job_id", "company_id", "company_name", "title", "description",
        "formatted_experience_level", "formatted_work_type", "location",
        "remote_allowed", "normalized_salary", "views", "applies",
        "original_listed_time", "expiry"])
    post = post[post["job_id"].isin(tech_ids)].reset_index(drop=True)

    # --- companies --------------------------------------------------------
    comp = pd.read_csv(companies_csv, low_memory=False,
                       usecols=["company_id", "name", "company_size"])
    emp = pd.read_csv(emp_counts_csv, low_memory=False)
    latest = emp.sort_values("time_recorded").groupby("company_id").last().reset_index()
    comp = comp.merge(latest[["company_id", "employee_count", "follower_count"]],
                      on="company_id", how="left")
    comp["size_bucket"] = comp["company_size"].map(
        lambda c: COMPANY_SIZE_CODE_MAP.get(int(c)).value if pd.notna(c) else None)
    companies = pd.DataFrame({
        "company_id": "li_" + comp["company_id"].astype("Int64").astype(str),
        "name": comp["name"],
        "employee_count": comp["employee_count"],
        "size_bucket": comp["size_bucket"],
        "follower_count": comp["follower_count"],
        "source": SourceSystem.LINKEDIN.value,
    })

    # --- jobs -------------------------------------------------------------
    sen = post["formatted_experience_level"].map(EXPERIENCE_LEVEL_MAP)
    yrs = sen.map(lambda s: SENIORITY_YEARS.get(s, (np.nan, np.nan)))
    jobs = pd.DataFrame({
        "job_id": "li_" + post["job_id"].astype(str),
        "company_id": np.where(post["company_id"].notna(),
                               "li_" + post["company_id"].astype("Int64").astype(str), None),
        "title_raw": post["title"],
        "title_family": [_title_family(t) for t in post["title"]],
        "seniority": sen.map(lambda s: s.value if pd.notna(s) else None),
        "min_years_exp": [y[0] for y in yrs],
        "max_years_exp": [y[1] for y in yrs],
        "comp_min": pd.to_numeric(post["normalized_salary"], errors="coerce"),
        "comp_max": pd.to_numeric(post["normalized_salary"], errors="coerce"),
        "location": post["location"],
        "remote_type": np.where(post["remote_allowed"] == 1.0, "remote", None),
        "applicant_count": pd.to_numeric(post["applies"], errors="coerce"),
        "views": pd.to_numeric(post["views"], errors="coerce"),
        "is_active": True,
        "source": SourceSystem.LINKEDIN.value,
    })

    # --- job_skill with must-have inference --------------------------------
    job_skill = _infer_must_have(post, js, tax)

    # title-family fallback from skills where the title was uninformative
    fam_by_job = _family_from_skills(job_skill, tax)
    mask = jobs["title_family"].isin([None, "software_general"])
    jobs.loc[mask, "title_family"] = (
        jobs.loc[mask, "job_id"].map(fam_by_job)
        .fillna(jobs.loc[mask, "title_family"]).fillna("software_general"))

    companies = companies[companies["company_id"].isin(set(jobs["company_id"].dropna()))]
    return jobs, job_skill, companies


def _title_family(title) -> str | None:
    if not isinstance(title, str):
        return None
    for rx, fam in _TITLE_FAMILY_RE:
        if rx.search(title):
            return fam
    return None


def _family_from_skills(job_skill: pd.DataFrame, tax: SkillTaxonomy) -> dict:
    """Family of the parent group holding the most IDF-weighted skill mass."""
    parent = {sid: (sk.parent_skill_id or "") for sid, sk in tax.skills.items()}
    d = job_skill.copy()
    d["parent"] = d["skill_id"].map(parent)
    d["w"] = d["skill_id"].map(lambda s: max(tax.idf(s), 0.01)) * d["importance"]

    group_of = {g: fam for fam, groups in FAMILY_BY_PARENT_GROUP.items() for g in groups}
    d["group"] = d["parent"].map(group_of)

    total = d.groupby("job_id")["w"].sum()
    mass = d.dropna(subset=["group"]).groupby(["job_id", "group"])["w"].sum()
    if mass.empty:
        return {}
    share = (mass / total.reindex(mass.index.get_level_values(0)).values)
    best = share.groupby(level=0).idxmax()
    bestv = share.groupby(level=0).max()
    return {jid: idx[1] for jid, idx, v in zip(best.index, best.values, bestv.values)
            if v >= FAMILY_MIN_SHARE}


def _infer_must_have(post: pd.DataFrame, js: pd.DataFrame,
                     tax: SkillTaxonomy) -> pd.DataFrame:
    """A skill first mentioned before the "nice to have" boundary is required.

    The corpus has no structured requirements field, so the section boundary in the
    description is used. It is a heuristic, but a transparent one -- and it makes
    `is_must_have` carry information instead of defaulting to a constant.
    """
    desc = dict(zip(post["job_id"], post["description"]))
    alias_re = tax._ci_re          # reuse the compiled alternation
    rows = []
    for jid, grp in js.groupby("job_id"):
        text = desc.get(jid) or ""
        low = text.lower()
        m = SOFT_SECTION_RE.search(text)
        boundary = m.start() if m else len(text)
        for sid in grp["skill_id"]:
            sk = tax.skills.get(sid)
            pos, hits = len(text), 0
            if sk:
                for a in sk.aliases:
                    i = low.find(a.lower())
                    if i >= 0:
                        pos = min(pos, i)
                        hits += low.count(a.lower())
            rows.append({
                "job_id": "li_" + str(jid),
                "skill_id": sid,
                "is_must_have": bool(pos < boundary),
                "importance": round(min(1.0, 0.4 + 0.15 * max(hits, 1)), 3),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

PATHS = dict(
    survey="data/raw/so_survey/so_2026.csv",
    postings="data/raw/linkedin/archive/postings.csv",
    companies="data/raw/linkedin/archive/companies/companies.csv",
    emp_counts="data/raw/linkedin/archive/companies/employee_counts.csv",
    taxonomy="data/processed/taxonomy.json",
    job_skills="data/processed/job_skills.parquet",
)
OUT = Path("data/processed")


def main(sample: int | None = None) -> None:
    tax = SkillTaxonomy.load(PATHS["taxonomy"])
    print(f"[ingest] taxonomy: {len(tax)} skills")

    users, user_skill, user_signal = ingest_users(PATHS["survey"], tax, sample)
    print(f"[ingest] users {len(users):,} | user_skill {len(user_skill):,} "
          f"| user_signal {len(user_signal):,}")

    jobs, job_skill, companies = ingest_jobs(
        PATHS["postings"], PATHS["companies"], PATHS["emp_counts"],
        PATHS["job_skills"], tax)
    print(f"[ingest] jobs {len(jobs):,} | job_skill {len(job_skill):,} "
          f"| companies {len(companies):,}")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in [("users", users), ("user_skill", user_skill),
                    ("user_signal", user_signal), ("jobs", jobs),
                    ("job_skill", job_skill), ("companies", companies)]:
        d.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"[ingest] wrote 6 parquet files to {OUT}/")

    print("\n--- company scale on ONE axis (the schema-alignment check) ---")
    u = users["org_size"].value_counts(normalize=True).rename("users")
    j = (jobs.merge(companies, on="company_id", how="left")["size_bucket"]
         .value_counts(normalize=True).rename("jobs"))
    print(pd.concat([u, j], axis=1).fillna(0).map(lambda v: f"{v:.1%}").to_string())

    print("\n--- job families ---")
    print(jobs["title_family"].value_counts().to_string())
    print(f"\n--- must-have share: {job_skill['is_must_have'].mean():.1%} of job-skill edges ---")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()
    main(args.sample)
