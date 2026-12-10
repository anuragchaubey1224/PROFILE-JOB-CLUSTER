"""
Canonical schema for the profile-job matching engine.

DESIGN: three layers, deliberately separated.

  Layer 0  RAW       Source files exactly as downloaded. Never mutated.
                     Lets us re-derive everything when rules change.
  Layer 1  CANONICAL Entity-resolved records (this module). Matching happens
                     on IDs from a controlled vocabulary, never on raw strings.
                     "ReactJS" / "React.js" / "react"  ->  one skill_id.
  Layer 2  DERIVED   Vectors, latent scores, clusters. Cheap to rebuild,
                     always versioned so A/B and rollback are possible.

WHY IT MATTERS
  Users and jobs arrive in completely different shapes (a survey row, a job
  posting, a resume PDF). The canonical layer is what makes them comparable.
  Add a new source => write a loader, not a new matching path.

TWO IDEAS THIS SCHEMA EXISTS TO SUPPORT
  1. theta_u (candidate seniority) and b_j (job demandingness) are each
     z-scored within their own population, so the gap theta_u - b_j is the
     "reach" of a job for a user. Skill rarity (IDF over the job corpus)
     weights b_j and both sides of skill_match; it is not in theta_u
    .
  2. Both users and jobs carry an archetype vector in the SAME space, so
     "this person suits early-stage startups" is a dot product, not a rule.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Controlled vocabularies
# ---------------------------------------------------------------------------

class SourceSystem(str, Enum):
    """Where a record came from. Kept on every row for debugging and for
    per-source quality weighting."""
    SO_SURVEY = "so_survey"
    LINKEDIN = "linkedin"
    RESUME = "resume"
    GITHUB = "github"        # not ingested yet; schema already supports it
    SYNTHETIC = "synthetic"  # scale tests only, never used in quality metrics


class SkillCategory(str, Enum):
    LANGUAGE = "language"
    FRAMEWORK = "framework"
    DATABASE = "database"
    CLOUD = "cloud"
    TOOL = "tool"
    DOMAIN = "domain"
    PRACTICE = "practice"


class SeniorityLevel(str, Enum):
    """Ordered. Use .ordinal for distance maths; over-qualification is a
    mismatch too, so the gap is signed, not absolute."""
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    PRINCIPAL = "principal"

    @property
    def ordinal(self) -> int:
        return _SENIORITY_ORDER[self]


_SENIORITY_ORDER = {
    SeniorityLevel.INTERN: 0,
    SeniorityLevel.JUNIOR: 1,
    SeniorityLevel.MID: 2,
    SeniorityLevel.SENIOR: 3,
    SeniorityLevel.STAFF: 4,
    SeniorityLevel.PRINCIPAL: 5,
}


class OrgSizeBucket(str, Enum):
    """Matches Stack Overflow's OrgSize buckets so the survey maps in cleanly,
    and LinkedIn employee counts bucket into the same scale."""
    SOLO = "solo"              # just me
    MICRO = "micro"            # 2-19
    SMALL = "small"            # 20-99
    MEDIUM = "medium"          # 100-499
    LARGE = "large"            # 500-4999
    ENTERPRISE = "enterprise"  # 5000+

    @property
    def ordinal(self) -> int:
        return _ORG_SIZE_ORDER[self]


_ORG_SIZE_ORDER = {
    OrgSizeBucket.SOLO: 0,
    OrgSizeBucket.MICRO: 1,
    OrgSizeBucket.SMALL: 2,
    OrgSizeBucket.MEDIUM: 3,
    OrgSizeBucket.LARGE: 4,
    OrgSizeBucket.ENTERPRISE: 5,
}


class EvidenceSource(str, Enum):
    """A skill claim is only as good as its evidence. Weights are applied in
    archetype.py; keeping the raw source here means the weights stay tunable."""
    SELF_DECLARED = "self_declared"
    SURVEY_DECLARED = "survey_declared"
    RESUME_PARSED = "resume_parsed"
    JD_EXTRACTED = "jd_extracted"
    GITHUB_VERIFIED = "github_verified"
    TEST_VERIFIED = "test_verified"


EVIDENCE_WEIGHT = {
    EvidenceSource.SELF_DECLARED: 0.60,
    EvidenceSource.SURVEY_DECLARED: 0.75,
    EvidenceSource.RESUME_PARSED: 0.70,
    EvidenceSource.JD_EXTRACTED: 1.00,
    EvidenceSource.GITHUB_VERIFIED: 1.00,
    EvidenceSource.TEST_VERIFIED: 1.00,
}


class RemoteType(str, Enum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


# ---------------------------------------------------------------------------
# Archetype space  --  users and jobs are projected into THESE SAME axes
# ---------------------------------------------------------------------------

ARCHETYPE_DIMS: tuple[str, ...] = (
    "builder_0to1",        # ships from scratch, side projects, wears many hats
    "algorithmic_depth",   # DSA / competitive programming / optimisation
    "systems_scale",       # distributed systems, infra, high QPS
    "research_depth",      # advanced degrees, publications, applied science
    "product_sense",       # owns user-facing outcomes, not just tickets
    "process_maturity",    # large-org practices: review, on-call, compliance
    "risk_tolerance",      # equity over cash, early-stage, independent work
    "generalist_breadth",  # spread across areas vs deep in one
)

ARCHETYPE_DIM_COUNT = len(ARCHETYPE_DIMS)


# ---------------------------------------------------------------------------
# LEAKAGE GUARD
# ---------------------------------------------------------------------------
# These fields are ground truth for evaluation. If any of them is ever used as
# a model input the evaluation becomes circular and meaningless. Enforced by
# assert_no_leakage() below and called from archetype.py / clustering.py.

EVAL_ONLY_FIELDS: frozenset[str] = frozenset({
    "org_size",    # validates the archetype hypothesis (startup vs big-co)
    "dev_type",    # validates clustering (does a cluster recover role family?)
    "comp_total",  # validates theta_u (does ability track compensation?)
})


def assert_no_leakage(feature_names) -> None:
    """Raise if a feature matrix contains an evaluation-only field."""
    leaked = sorted(set(feature_names) & EVAL_ONLY_FIELDS)
    if leaked:
        raise ValueError(
            f"Leakage: evaluation-only field(s) used as model input: {leaked}. "
            f"These are held out to validate the model, not to train it."
        )


# ---------------------------------------------------------------------------
# Layer 1 : canonical entities
# ---------------------------------------------------------------------------

class Model(BaseModel):
    model_config = ConfigDict(use_enum_values=False, extra="forbid")


class Skill(Model):
    """Taxonomy node. `aliases` is what makes entity resolution possible;
    `parent_skill_id` is what gives partial credit (Vue ~ React via
    'frontend framework') instead of a hard 0."""
    skill_id: str
    canonical_name: str
    category: SkillCategory
    aliases: list[str] = Field(default_factory=list)
    parent_skill_id: Optional[str] = None
    idf: Optional[float] = None  # rarity over the job corpus; anchors theta/b


class Company(Model):
    company_id: str
    name: str
    employee_count: Optional[int] = None
    size_bucket: Optional[OrgSizeBucket] = None
    industry: Optional[str] = None
    source: SourceSystem = SourceSystem.LINKEDIN


class UserProfile(Model):
    """One candidate. Sources differ wildly in what they provide, so almost
    everything is Optional and coverage is tracked explicitly rather than
    silently imputed."""
    user_id: str
    source: SourceSystem

    years_code: Optional[float] = None       # incl. hobby years
    years_code_pro: Optional[float] = None   # professional only
    seniority: Optional[SeniorityLevel] = None
    edu_level: Optional[str] = None
    country: Optional[str] = None
    remote_pref: Optional[RemoteType] = None
    employment_type: Optional[str] = None
    learn_code: Optional[str] = None         # self-taught vs formal

    # --- EVAL ONLY: held out, never a feature. See EVAL_ONLY_FIELDS. ---
    org_size: Optional[OrgSizeBucket] = None
    dev_type: Optional[str] = None
    comp_total: Optional[float] = None

    profile_completeness: float = 0.0
    ingested_at: datetime = Field(default_factory=datetime.utcnow)


class UserSkill(Model):
    """Edge, not a column. A user has many skills with different evidence and
    different recency -- a list column could not express that."""
    user_id: str
    skill_id: str
    proficiency: float = Field(ge=0.0, le=1.0, default=0.5)
    evidence: EvidenceSource = EvidenceSource.SELF_DECLARED
    last_used_year: Optional[int] = None

    @property
    def effective_weight(self) -> float:
        """Proficiency discounted by how trustworthy the evidence is.
        Recency decay is applied in archetype.py where 'now' is known."""
        return self.proficiency * EVIDENCE_WEIGHT[self.evidence]


class UserSignal(Model):
    """Open-ended slot for profile evidence that is not a skill.

    This is the extension point. GitHub stars, commit cadence, Codeforces
    rating, hackathon wins and publications all land here as (type, value)
    rows -- no migration, no new table, no change to the matching path.
    Today only survey-derived signals are populated.
    """
    user_id: str
    signal_type: str
    value: float
    source: SourceSystem
    verified_at: Optional[date] = None


class UserPreference(Model):
    """Hard constraints FILTER, soft preferences SCORE. Collapsing the two is
    the most common way a recommender shows people jobs they cannot take."""
    user_id: str
    pref_type: str          # location | remote | comp_min | org_size | ...
    value: str
    weight: float = 1.0
    is_hard_constraint: bool = False


class Job(Model):
    job_id: str
    company_id: Optional[str] = None
    title_raw: str
    title_family: Optional[str] = None       # backend | ml | frontend | ...
    seniority: Optional[SeniorityLevel] = None

    min_years_exp: Optional[float] = None
    max_years_exp: Optional[float] = None
    comp_min: Optional[float] = None
    comp_max: Optional[float] = None

    location: Optional[str] = None
    remote_type: Optional[RemoteType] = None
    posted_at: Optional[date] = None
    expires_at: Optional[date] = None
    is_active: bool = True
    applicant_count: Optional[int] = None    # competition / liquidity signal

    description: Optional[str] = None
    source: SourceSystem = SourceSystem.LINKEDIN


class JobSkill(Model):
    """`is_must_have` is the single highest-value field on this table: a job
    asking for Kubernetes as a nice-to-have is a different job from one that
    will not interview without it."""
    job_id: str
    skill_id: str
    importance: float = Field(ge=0.0, le=1.0, default=0.5)
    is_must_have: bool = False


class Interaction(Model):
    """Graded implicit feedback. Empty for the public datasets used here --
    present so the learned ranker has somewhere to read from on day one.
    `position_shown` exists because without it position bias cannot be
    corrected and the model just learns 'what was shown at the top'."""
    user_id: str
    job_id: str
    event_type: str          # impression|click|save|apply|shortlist|offer
    occurred_at: datetime
    position_shown: Optional[int] = None
    source: SourceSystem = SourceSystem.SYNTHETIC


# ---------------------------------------------------------------------------
# Layer 2 : derived
# ---------------------------------------------------------------------------

class UserVector(Model):
    user_id: str
    theta: float                           # latent ability, z-scored
    archetype: list[float]                 # len == ARCHETYPE_DIM_COUNT
    text_embedding: Optional[list[float]] = None
    skill_coverage: float = 0.0            # how much evidence backs theta
    feature_version: str = SCHEMA_VERSION


class JobVector(Model):
    job_id: str
    bar: float                             # latent bar b_j, SAME scale as theta
    archetype: list[float]
    text_embedding: Optional[list[float]] = None
    feature_version: str = SCHEMA_VERSION


class Cluster(Model):
    """Two-level: level 0 = role family, level 1 = archetype within family.
    `persona_label` is generated from distinguishing skills, not hand-written."""
    cluster_id: str
    level: int
    parent_cluster_id: Optional[str] = None
    centroid: list[float]
    persona_label: Optional[str] = None
    size: int = 0
    method: str = "louvain"                # louvain | kmeans
    cluster_version: str = SCHEMA_VERSION


class ClusterMembership(Model):
    """Soft by design. People are mixtures -- 0.6 startup-builder / 0.4
    big-tech-algorithmic is a real profile, and forcing a hard assignment
    throws that away."""
    user_id: str
    cluster_id: str
    weight: float = Field(ge=0.0, le=1.0, default=1.0)
    is_primary: bool = True
    cluster_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Physical schema
# ---------------------------------------------------------------------------
# SQLite here so the whole project runs with zero infrastructure. The DDL maps
# 1:1 to Postgres apart from the vector columns, which would become pgvector
# columns with an HNSW index (see README "Scaling" for the serving path).

DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS skill (
    skill_id        TEXT PRIMARY KEY,
    canonical_name  TEXT NOT NULL,
    category        TEXT NOT NULL,
    aliases         TEXT,                    -- JSON array
    parent_skill_id TEXT REFERENCES skill(skill_id),
    idf             REAL
);

CREATE TABLE IF NOT EXISTS company (
    company_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    employee_count INTEGER,
    size_bucket    TEXT,
    industry       TEXT,
    source         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profile (
    user_id              TEXT PRIMARY KEY,
    source               TEXT NOT NULL,
    years_code           REAL,
    years_code_pro       REAL,
    seniority            TEXT,
    edu_level            TEXT,
    country              TEXT,
    remote_pref          TEXT,
    employment_type      TEXT,
    learn_code           TEXT,
    -- eval-only columns: held out, never read by feature code
    org_size             TEXT,
    dev_type             TEXT,
    comp_total           REAL,
    profile_completeness REAL DEFAULT 0,
    ingested_at          TEXT
);

CREATE TABLE IF NOT EXISTS user_skill (
    user_id        TEXT NOT NULL REFERENCES user_profile(user_id),
    skill_id       TEXT NOT NULL REFERENCES skill(skill_id),
    proficiency    REAL DEFAULT 0.5,
    evidence       TEXT NOT NULL,
    last_used_year INTEGER,
    PRIMARY KEY (user_id, skill_id)
);
CREATE INDEX IF NOT EXISTS ix_user_skill_skill ON user_skill(skill_id);

CREATE TABLE IF NOT EXISTS user_signal (
    user_id     TEXT NOT NULL REFERENCES user_profile(user_id),
    signal_type TEXT NOT NULL,
    value       REAL NOT NULL,
    source      TEXT NOT NULL,
    verified_at TEXT,
    PRIMARY KEY (user_id, signal_type, source)
);

CREATE TABLE IF NOT EXISTS user_preference (
    user_id            TEXT NOT NULL REFERENCES user_profile(user_id),
    pref_type          TEXT NOT NULL,
    value              TEXT NOT NULL,
    weight             REAL DEFAULT 1.0,
    is_hard_constraint INTEGER DEFAULT 0,
    PRIMARY KEY (user_id, pref_type)
);

CREATE TABLE IF NOT EXISTS job (
    job_id          TEXT PRIMARY KEY,
    company_id      TEXT REFERENCES company(company_id),
    title_raw       TEXT NOT NULL,
    title_family    TEXT,
    seniority       TEXT,
    min_years_exp   REAL,
    max_years_exp   REAL,
    comp_min        REAL,
    comp_max        REAL,
    location        TEXT,
    remote_type     TEXT,
    posted_at       TEXT,
    expires_at      TEXT,
    is_active       INTEGER DEFAULT 1,
    applicant_count INTEGER,
    description     TEXT,
    source          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_job_family ON job(title_family, seniority);
CREATE INDEX IF NOT EXISTS ix_job_active ON job(is_active);

CREATE TABLE IF NOT EXISTS job_skill (
    job_id       TEXT NOT NULL REFERENCES job(job_id),
    skill_id     TEXT NOT NULL REFERENCES skill(skill_id),
    importance   REAL DEFAULT 0.5,
    is_must_have INTEGER DEFAULT 0,
    PRIMARY KEY (job_id, skill_id)
);
-- inverted index: the retrieval stage walks skill -> jobs
CREATE INDEX IF NOT EXISTS ix_job_skill_skill ON job_skill(skill_id, is_must_have);

CREATE TABLE IF NOT EXISTS interaction (
    user_id        TEXT NOT NULL,
    job_id         TEXT NOT NULL,
    event_type     TEXT NOT NULL,
    occurred_at    TEXT NOT NULL,
    position_shown INTEGER,
    source         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_interaction_user ON interaction(user_id, occurred_at);

CREATE TABLE IF NOT EXISTS user_vector (
    user_id         TEXT PRIMARY KEY REFERENCES user_profile(user_id),
    theta           REAL NOT NULL,
    archetype       TEXT NOT NULL,           -- JSON array -> pgvector in prod
    text_embedding  TEXT,
    skill_coverage  REAL DEFAULT 0,
    feature_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_vector (
    job_id          TEXT PRIMARY KEY REFERENCES job(job_id),
    bar             REAL NOT NULL,
    archetype       TEXT NOT NULL,
    text_embedding  TEXT,
    feature_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster (
    cluster_id        TEXT PRIMARY KEY,
    level             INTEGER NOT NULL,
    parent_cluster_id TEXT REFERENCES cluster(cluster_id),
    centroid          TEXT NOT NULL,
    persona_label     TEXT,
    size              INTEGER DEFAULT 0,
    method            TEXT NOT NULL,
    cluster_version   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_membership (
    user_id         TEXT NOT NULL REFERENCES user_profile(user_id),
    cluster_id      TEXT NOT NULL REFERENCES cluster(cluster_id),
    weight          REAL DEFAULT 1.0,
    is_primary      INTEGER DEFAULT 1,
    cluster_version TEXT NOT NULL,
    PRIMARY KEY (user_id, cluster_id, cluster_version)
);
CREATE INDEX IF NOT EXISTS ix_membership_cluster ON cluster_membership(cluster_id);

-- Precomputed per-cluster candidate pool.
-- This is the scale mechanism: recommendations are computed once per cluster,
-- then re-ranked per user. Cluster for RECALL, personalise for PRECISION.
CREATE TABLE IF NOT EXISTS cluster_job_pool (
    cluster_id      TEXT NOT NULL REFERENCES cluster(cluster_id),
    job_id          TEXT NOT NULL REFERENCES job(job_id),
    pool_score      REAL NOT NULL,
    rank            INTEGER NOT NULL,
    cluster_version TEXT NOT NULL,
    refreshed_at    TEXT,
    PRIMARY KEY (cluster_id, job_id, cluster_version)
);
"""


def create_db(path: str = "data/processed/matching.db"):
    """Create (or open) the SQLite database with the canonical schema."""
    import pathlib
    import sqlite3

    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(DDL)
    conn.commit()
    return conn


if __name__ == "__main__":
    conn = create_db()
    tables = [
        r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]
    print(f"schema v{SCHEMA_VERSION}: {len(tables)} tables")
    for t in tables:
        n = len(list(conn.execute(f"PRAGMA table_info({t})")))
        print(f"  {t:<22} {n} cols")
    print(f"\narchetype dims ({ARCHETYPE_DIM_COUNT}): {', '.join(ARCHETYPE_DIMS)}")
    print(f"eval-only (leakage-guarded): {sorted(EVAL_ONLY_FIELDS)}")
