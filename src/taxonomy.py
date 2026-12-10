"""
Skill taxonomy: the shared vocabulary that makes users and jobs comparable.

This module is on the critical path because it does three jobs at once:

  1. SHARED VOCABULARY  Survey skills and job-description text both resolve to the
     same `skill_id`. Without this there is no common space and nothing downstream
     works.
  2. DOMAIN FILTER      A posting mentioning >= MIN_TECH_SKILLS canonical skills is a
     technical posting. No separate classifier is needed.
  3. IDF ANCHOR         Skill rarity measured over the job corpus. It joins the two
     sides inside `skill_match`, where a user's skills and a job's requirements are
     weighted by the SAME idf vector. It no longer appears in theta_u: the user side
     of the rarity sum turned out to measure survey verbosity rather than level
    . b_j still uses it.

WHY THE JOB CORPUS NEEDS TEXT EXTRACTION
  LinkedIn ships `job_skills.csv`, but its vocabulary is 35 broad job FUNCTIONS
  (Engineering, Sales, Marketing...), not technical skills. It cannot be the shared
  vocabulary. `description` has 100% coverage, so skills are extracted from text.
 

THE HARD PART: FALSE POSITIVES
  Several real skill names are ordinary English words ("Go", "C", "R", "Make",
  "Rust", "Cursor"). Matching them naively tags almost every posting. Three defences:
    - EXCLUDE_FROM_TEXT  names too ambiguous to recover from prose at all
    - CASE_SENSITIVE     matched with exact case and strict boundaries
    - everything else    case-insensitive with word boundaries
  Skills excluded from text extraction remain in the taxonomy; they are simply never
  inferred from a job description.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Source configuration
# ---------------------------------------------------------------------------

SURVEY_SKILL_COLUMNS: dict[str, str] = {
    "LanguagesHaveWorkedWith": "language",
    "DatabasesHaveWorkedWith": "database",
    "CloudPlatHaveWorkedWith": "cloud",
    "WebFrameworkHaveWorkedWith": "framework",
    "CodeTestHaveWorkedWith": "tool",
    "DevIDEHaveWorkedWith": "tool",
}

# Survey "escape hatch" options carry no information.
DROP_EXACT = {"Other, please specify", "Other (please specify)", "Other"}

MIN_TECH_SKILLS = 2  # a posting needs this many canonical skills to count as technical


# ---------------------------------------------------------------------------
# Disambiguation
# ---------------------------------------------------------------------------
# Ordinary English words that happen to be product names. Recovering these from
# prose is not reliable, so they are never extracted from job text.
EXCLUDE_FROM_TEXT = {
    "Make", "APT", "Canary", "Graphite", "Ada", "Nano", "Nix", "H2", "Pacman",
    "Ninja", "Cursor", "Bun", "Koa", "Zed", "Kiro", "Trae", "Mojo", "Gleam",
    "Hono", "Replit", "Composer", "Render", "Astro", "Remix", "Rider",
    # Added after an empirical false-positive audit over 30,000 real postings
    # Each of these was found ALONE in a
    # posting far more often than alongside other technologies -- the signature of
    # a false positive, since a genuine technical posting virtually never mentions
    # exactly one technology.
    "pip",      # 15/16 alone  -- "Sr. Manager, Regulatory Affairs"
    "uv",       # 10/14 alone  -- "Chemist I" (ultraviolet)
    "Railway",  #  3/3  alone  -- "Rail E&P Electrician"
    "Prolog",   #  2/2  alone
    "Delphi",   #  9/16 alone  -- Delphi is also a consultancy
    "Vim",      #  2/4  alone  -- "OpenText (VIM)" = Vendor Invoice Management
}

# Matched with exact case and strict boundaries. Short or capitalised-word names.
CASE_SENSITIVE = {
    "C#", "F#", "C++", "Rust", "Swift", "Dart", "Zig",
    "Lua", "Elixir", "Julia", "Scala", "Kotlin", "Perl", "Vite", "Deno", "Axum",
}

# One- and two-character names ("C", "R", "Go") appear constantly in ordinary prose
# -- an initial, the start of a sentence, a bullet label. Case sensitivity is not
# enough: a real posting for a Dental CAD/CAM Designer matched "R", and an IT Manager
# posting matched "Go".
#
# These names are therefore NEVER matched by the generic alternation. They are only
# recognised through explicit patterns that carry their own evidence -- an adjacent
# language, or a qualifying word. Precision is chosen over recall here: missing a Go
# role costs one posting, while tagging thousands of non-technical postings as
# technical would corrupt the entire job corpus.
CONTEXT_REQUIRED: dict[str, list[str]] = {
    "Go": [
        r"\bGolang\b",
        r"\bGo\s+(?:programming|language|lang|developer|routines?|modules?|services?)\b",
        r"(?:Python|Java|Rust|C\+\+|Node\.?js|Ruby|Scala|Kotlin|Elixir)\s*[,/]\s*Go\b",
        r"\bGo\s*[,/]\s*(?:Python|Java|Rust|C\+\+|Node\.?js|Ruby|Scala|Kotlin)\b",
        r"\b(?:in|using|written\s+in)\s+Go\b(?=\s*[,.;)]|\s+(?:and|or)\b)",
    ],
    "R": [
        r"\bR\s+(?:programming|language|statistical|Studio|Shiny|scripts?)\b",
        r"\bRStudio\b",
        r"(?:Python|SAS|SPSS|MATLAB|Stata|Julia)\s*[,/]\s*R\b",
        r"\bR\s*[,/]\s*(?:Python|SAS|SPSS|MATLAB|Stata|Julia)\b",
    ],
    "C": [
        r"\bC\s*/\s*C\+\+",
        r"\bC\+\+\s*/\s*C\b",
        r"\b(?:ANSI|Embedded|Objective)\s+C\b",
        r"\bC\s+programming\b",
        r"\bC\s*,\s*C\+\+",
    ],
    # --- valuable names that are also ordinary words or place names. Kept, but
    # only recognised when the surrounding text carries the evidence. ---
    "Assembly": [
        r"\bassembly\s+(?:language|code|programming|routines?)\b",
        r"\b(?:x86|x64|ARM|MIPS|RISC-V|AVR|8051|6502)\s+assembly\b",
    ],
    "Cargo": [
        r"\bcargo\s+(?:build|run|test|install|crate|workspace)\b",
        r"\bCargo\.toml\b",
        r"\brust\b[^.]{0,80}\bcargo\b",
    ],
    "Express": [
        r"\bexpress\.?js\b", r"\bexpressjs\b",
        r"\bexpress\s+(?:framework|server|middleware|router|app)\b",
        r"\bnode\.?js\b[^.]{0,70}\bexpress\b",
        r"\bexpress\b[^.]{0,50}\bnode\.?js\b",
    ],
    "Phoenix": [
        r"\bphoenix\s+(?:framework|liveview)\b",
        r"\belixir\b[^.]{0,90}\bphoenix\b",
        r"\bphoenix\b[^.]{0,90}\belixir\b",
    ],
    "Elixir": [
        r"\belixir\s+(?:programming|language|developer|umbrella)\b",
        r"\belixir\b[^.]{0,70}(?:phoenix|erlang|otp|beam)\b",
        r"(?:phoenix|erlang|otp)\b[^.]{0,70}\belixir\b",
    ],
    "Cypress": [
        r"\bcypress\.?io\b",
        r"\bcypress\s+(?:test|testing|e2e|automation|suite)\b",
        r"(?:playwright|selenium|jest|vitest|e2e)\b[^.]{0,70}\bcypress\b",
    ],
    "Sentry": [
        r"\bsentry\.?io\b",
        r"\bsentry\s+(?:error|monitoring|tracking|alerts?)\b",
        r"(?:datadog|new\s+relic|grafana|observability)\b[^.]{0,70}\bsentry\b",
    ],
    "Swift": [
        r"\bSwiftUI\b",
        r"\bSwift\s+(?:programming|language|developer|package)\b",
        r"(?:iOS|Xcode|Objective-C|macOS|watchOS|CocoaPods)\b[^.]{0,90}\bSwift\b",
        r"\bSwift\b[^.]{0,90}(?:iOS|Xcode|Objective-C|macOS)\b",
    ],
    "React": [
        r"\breact\.?js\b", r"\breactjs\b", r"\breact\s+native\b",
        r"\breact\s+(?:hooks?|components?|router|developer|framework|library|ecosystem)\b",
        r"(?:javascript|typescript|frontend|front-end|redux|next\.?js|angular|vue)\b[^.]{0,80}\breact\b",
        r"\breact\b[^.]{0,80}(?:javascript|typescript|redux|next\.?js|frontend|node\.?js)\b",
    ],
    "Helm": [
        r"\bhelm\s+(?:charts?|install|repo|release)\b",
        r"(?:kubernetes|k8s|kubectl|argo|openshift)\b[^.]{0,70}\bhelm\b",
        r"\bhelm\b[^.]{0,70}(?:kubernetes|k8s|kubectl)\b",
    ],
    "Ruby on Rails": [
        r"\bruby\s+on\s+rails\b", r"\bror\b(?=\s+(?:developer|framework))",
        r"\brails\s+(?:application|app|developer|framework|console|migrations?)\b",
        r"\bruby\b[^.]{0,60}\brails\b",
    ],
    "Oracle": [
        r"\bOracle\s+(?:Database|DB|SQL|RAC|Exadata|19c|12c|21c|Autonomous)\b",
        r"\bPL\s*/\s*SQL\b",
        r"(?:MySQL|PostgreSQL|SQL\s+Server|MongoDB|DB2)\b[^.]{0,70}\bOracle\b",
        r"\bOracle\b[^.]{0,70}(?:MySQL|PostgreSQL|SQL\s+Server|DB2)\b",
    ],
}

# Only these context patterns need exact case. The rest are matched
# case-insensitively, because their evidence comes from adjacent words rather
# than from capitalisation.
CONTEXT_CASE_SENSITIVE = {"Go", "R", "C", "Swift"}

# Aliases the automatic generator cannot infer. Lower-cased on use.
ALIAS_OVERRIDES: dict[str, list[str]] = {
    "Bash/Shell (all shells)": ["bash", "shell scripting", "shell script", "zsh", "sh"],
    "Amazon Web Services (AWS)": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "Microsoft Azure": ["azure", "microsoft azure", "azure cloud"],
    "Google Cloud": ["gcp", "google cloud platform", "google cloud"],
    "Docker / Docker Compose": ["docker", "docker compose", "containerization"],
    "Kubernetes": ["kubernetes", "k8s", "eks", "aks", "gke"],
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "Microsoft SQL Server": ["sql server", "mssql", "t-sql", "tsql"],
    "JavaScript": ["javascript", "java script", "es6", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "HTML/CSS": ["html", "css", "html5", "css3", "scss", "sass"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Vue.js": ["vue.js", "vuejs", "vue"],
    "Next.js": ["next.js", "nextjs"],
    "Nuxt.js": ["nuxt.js", "nuxtjs", "nuxt"],
    "ASP.NET Core": ["asp.net core", "aspnet core", ".net core", "dotnet core"],
    "ASP.NET": ["asp.net", "aspnet"],
    # bare "spring" removed: it matched "Spring 2025", "Spring semester"
    "Spring Boot": ["spring boot", "springboot", "spring framework"],
    "Visual Basic (.Net)": ["visual basic", "vb.net"],
    "Objective-C": ["objective-c", "objective c", "objc"],
    "Postman / Newman": ["postman", "newman"],
    "SonarQube / SonarCloud": ["sonarqube", "sonarcloud", "sonar"],
    "RubyGems / Bundler": ["rubygems", "bundler"],
    "Jupyter Notebook/JupyterLab": ["jupyter", "jupyter notebook", "jupyterlab"],
    "Oracle Cloud Infrastructure (OCI)": ["oracle cloud", "oci"],
    "Visual Studio Code": ["visual studio code", "vscode", "vs code"],
    "IntelliJ IDEA": ["intellij idea", "intellij"],
    "Amazon Redshift": ["amazon redshift", "redshift"],
    "Cloud Firestore": ["cloud firestore", "firestore"],
    "Firebase Realtime Database": ["firebase realtime database", "firebase database"],
    # bare "elk" removed: it matched the place name "Elk River, MN"
    "Elasticsearch": ["elasticsearch", "elastic search", "opensearch"],
    "Terraform": ["terraform", "hcl", "infrastructure as code"],
    "C#": ["c#", "csharp", "c sharp"],
    "F#": ["f#", "fsharp"],
    "C++": ["c++", "cpp"],
    "Go": ["golang"],          # "Go" itself handled case-sensitively
    "R": [],                   # too ambiguous for aliases; exact-case only
    "C": [],
    "GitHub Codespaces": ["github codespaces", "codespaces"],
    "Databricks SQL": ["databricks", "databricks sql"],
    "IBM DB2": ["db2", "ibm db2"],
    "Microsoft Access": ["microsoft access", "ms access"],
}

# ---------------------------------------------------------------------------
# Hierarchy -- gives PARTIAL CREDIT instead of a hard zero.
# A Vue developer is not a 0 for a React role; they share `frontend_framework`.
# ---------------------------------------------------------------------------
PARENT_GROUPS: dict[str, list[str]] = {
    "frontend_framework": ["React", "Vue.js", "Angular", "AngularJS", "Svelte",
                           "Preact", "SolidJS", "htmx", "jQuery", "Blazor"],
    "meta_framework": ["Next.js", "Nuxt.js", "SvelteKit", "Remix", "Astro"],
    "backend_framework": ["Express", "FastAPI", "Django", "Flask", "Spring Boot",
                          "ASP.NET Core", "ASP.NET", "Laravel", "Ruby on Rails",
                          "NestJS", "Symfony", "Phoenix", "Axum", "Fastify",
                          "Hono", "Koa", "Deno", "Node.js"],
    "cms": ["WordPress", "Drupal"],
    "relational_db": ["PostgreSQL", "MySQL", "MariaDB", "SQLite", "Oracle",
                      "Microsoft SQL Server", "IBM DB2", "H2", "Cockroachdb",
                      "Microsoft Access"],
    "nosql_db": ["MongoDB", "Dynamodb", "Cloud Firestore", "Cassandra",
                 "Cosmos DB", "Firebase Realtime Database", "Pocketbase",
                 "Supabase", "Datomic"],
    "cache_db": ["Redis", "Valkey"],
    "search_db": ["Elasticsearch"],
    "analytics_db": ["BigQuery", "Snowflake", "Amazon Redshift", "Clickhouse",
                     "DuckDB", "Databricks SQL", "InfluxDB"],
    "graph_db": ["Neo4J"],
    "cloud_provider": ["Amazon Web Services (AWS)", "Microsoft Azure", "Google Cloud",
                       "DigitalOcean", "Oracle Cloud Infrastructure (OCI)",
                       "IBM Cloud", "Hetzner Cloud", "OVHcloud", "Vultr", "Scaleway",
                       "Cloudflare"],
    "paas": ["Vercel", "Netlify", "Heroku", "Fly.io", "Render", "Railway", "Firebase"],
    "container": ["Docker / Docker Compose", "Kubernetes", "Podman", "Helm",
                  "OpenShift", "Rancher"],
    "iac": ["Terraform", "Ansible", "Pulumi", "OpenTofu"],
    "build_tool": ["Make", "CMake", "Gradle", "Maven", "Bazel", "MSBuild", "Ninja",
                   "Webpack", "Vite"],
    "package_manager": ["npm", "pip", "Yarn", "pnpm", "NuGet", "Cargo", "APT",
                        "Homebrew", "Winget", "Chocolatey", "Composer", "Poetry",
                        "Conda", "uv", "Bun", "RubyGems / Bundler", "Pacman", "Nix"],
    "testing": ["pytest", "JUnit", "Jest", "Vitest", "Playwright", "Selenium",
                "Cypress", "Mocha", "NUnit", "xUnit.net", "TestNG", "RSpec",
                "Cucumber", "Robot Framework", "Appium", "Testcontainers", "k6",
                "BrowserStack"],
    "code_quality": ["ESLint", "SonarQube / SonarCloud", "CodeQL", "Snyk Code",
                     "Semgrep", "JaCoCo", "Codecov", "DeepSource", "Sourcery",
                     "CodeRabbit", "Qodo", "Ellipsis", "Greptile"],
    "observability": ["Sentry", "Datadog", "New Relic", "Graphite", "Canary"],
    "api_tool": ["Postman / Newman"],
    "ide": ["Visual Studio Code", "Visual Studio", "Vim", "Neovim", "IntelliJ IDEA",
            "PyCharm", "Android Studio", "Xcode", "Sublime Text", "Notepad++",
            "Nano", "Emacs", "Eclipse", "NetBeans", "Rider", "WebStorm", "PhpStorm",
            "CLion", "GoLand", "RubyMine", "RustRover", "VSCodium", "Zed", "Cursor",
            "Windsurf", "Kiro", "Trae", "Replit", "GitHub Codespaces",
            "Jupyter Notebook/JupyterLab"],
    "jvm_language": ["Java", "Kotlin", "Scala", "Groovy", "Clojure"],
    "systems_language": ["C", "C++", "Rust", "Zig", "Assembly", "Ada", "Fortran"],
    "dotnet_language": ["C#", "F#", "Visual Basic (.Net)"],
    "script_language": ["Python", "Ruby", "PHP", "Perl", "JavaScript",
                        "TypeScript", "Bash/Shell (all shells)", "PowerShell",
                        "MicroPython", "Go", "Mojo"],
    "markup": ["HTML/CSS"],
    "functional_language": ["Haskell", "Elixir", "Erlang", "OCaml", "Lisp",
                            "Gleam", "Prolog"],
    "data_language": ["R", "MATLAB", "Julia", "SQL"],
    "legacy_language": ["COBOL", "Delphi", "Visual Basic (.Net)", "VBA"],
    "gamedev_language": ["GDScript", "Lua"],
    "web3_language": ["Solidity"],
    "mobile_language": ["Swift", "Objective-C", "Dart"],
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _slug(name: str) -> str:
    """Stable, readable skill_id."""
    s = re.sub(r"\([^)]*\)", " ", name)          # drop parentheticals
    s = s.replace("+", "p").replace("#", "sharp").replace(".", "_")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return re.sub(r"_+", "_", s) or "unknown"


def _auto_aliases(name: str) -> list[str]:
    """Variants derivable from the name itself."""
    out = {name.lower()}
    bare = re.sub(r"\s*\([^)]*\)", "", name).strip()
    out.add(bare.lower())
    if m := re.search(r"\(([^)]*)\)", name):      # the text inside parentheses
        inner = m.group(1).strip()
        if 1 < len(inner) <= 24 and "all shells" not in inner.lower():
            out.add(inner.lower())
    for part in re.split(r"\s*/\s*", bare):       # "Postman / Newman"
        if len(part.strip()) > 2:
            out.add(part.strip().lower())
    return sorted(a for a in out if a)


@dataclass
class Skill:
    skill_id: str
    canonical_name: str
    category: str
    aliases: list[str] = field(default_factory=list)
    parent_skill_id: str | None = None
    idf: float = 0.0
    doc_freq: int = 0


class SkillTaxonomy:
    """Canonical skill vocabulary plus text extraction and rarity weighting."""

    def __init__(self, skills: list[Skill]):
        self.skills: dict[str, Skill] = {s.skill_id: s for s in skills}
        self._alias_to_id: dict[str, str] = {}
        for s in skills:
            for a in s.aliases:
                self._alias_to_id.setdefault(a.lower(), s.skill_id)
        self._compile()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_survey(cls, survey_csv: str | Path) -> "SkillTaxonomy":
        import pandas as pd

        df = pd.read_csv(survey_csv, low_memory=False,
                         usecols=list(SURVEY_SKILL_COLUMNS))
        name_to_cat: dict[str, str] = {}
        for col, cat in SURVEY_SKILL_COLUMNS.items():
            for value in df[col].dropna():
                for raw in str(value).split(";"):
                    raw = raw.strip()
                    if raw and raw not in DROP_EXACT:
                        name_to_cat.setdefault(raw, cat)

        parent_of: dict[str, str] = {}
        for parent, members in PARENT_GROUPS.items():
            for m in members:
                parent_of[m] = parent

        skills: list[Skill] = []
        for name, cat in sorted(name_to_cat.items()):
            aliases = set(_auto_aliases(name))
            aliases.update(a.lower() for a in ALIAS_OVERRIDES.get(name, []))
            if name in CASE_SENSITIVE:
                aliases = {name}                  # exact case only
            skills.append(Skill(
                skill_id=_slug(name),
                canonical_name=name,
                category=cat,
                aliases=sorted(aliases),
                parent_skill_id=parent_of.get(name),
            ))
        return cls(skills)

    # -- text extraction ----------------------------------------------------

    def _compile(self) -> None:
        """Two alternation regexes: one case-insensitive, one exact-case.

        A single alternation per mode means one pass over each document instead of
        one pass per skill -- the difference between seconds and many minutes over
        124k job descriptions.
        """
        ci_terms: list[tuple[str, str]] = []
        cs_terms: list[tuple[str, str]] = []
        for s in self.skills.values():
            if s.canonical_name in EXCLUDE_FROM_TEXT:
                continue
            if s.canonical_name in CONTEXT_REQUIRED:
                continue        # handled by self._ctx_patterns
            bucket = cs_terms if s.canonical_name in CASE_SENSITIVE else ci_terms
            for a in s.aliases:
                term = a if bucket is cs_terms else a.lower()
                if len(term) >= 2 or bucket is cs_terms:
                    bucket.append((term, s.skill_id))

        # context-required skills: explicit evidence-carrying patterns only
        self._ctx_patterns: list[tuple[object, str]] = []
        for s in self.skills.values():
            flags = 0 if s.canonical_name in CONTEXT_CASE_SENSITIVE else re.IGNORECASE
            for pat in CONTEXT_REQUIRED.get(s.canonical_name, []):
                self._ctx_patterns.append((re.compile(pat, flags), s.skill_id))

        self._ci_lookup = {t: sid for t, sid in ci_terms}
        self._cs_lookup = {t: sid for t, sid in cs_terms}
        # ci_terms are already lower-cased, so the text is lower-cased once per
        # document instead of using re.IGNORECASE. Measured on 1,500 real postings:
        # 1.8x faster with byte-identical results (1500/1500 agreement).
        self._ci_re = self._alternation([t for t, _ in ci_terms], 0)
        self._cs_re = self._alternation([t for t, _ in cs_terms], 0)

    @staticmethod
    def _alternation(terms: list[str], flags: int):
        if not terms:
            return None
        # Longest first so "asp.net core" wins over "asp.net".
        terms = sorted(set(terms), key=len, reverse=True)
        body = "|".join(re.escape(t) for t in terms)
        # Boundaries that tolerate symbols: C++ and C# must still match.
        #
        # '.' is deliberately NOT in the trailing class. Including it broke "C++."
        # at the end of a sentence. It is unnecessary anyway: terms are sorted
        # longest-first, so "node.js" is attempted before any shorter prefix at the
        # same position and wins on its own.
        return re.compile(rf"(?<![A-Za-z0-9_])(?:{body})(?![A-Za-z0-9_+#])", flags)

    def extract_from_text(self, text: str) -> set[str]:
        """Canonical skill_ids mentioned in a block of prose."""
        if not text:
            return set()
        found: set[str] = set()
        if self._ci_re is not None:
            lowered = text.lower()
            for m in self._ci_re.finditer(lowered):
                sid = self._ci_lookup.get(m.group(0))
                if sid:
                    found.add(sid)
        if self._cs_re is not None:
            for m in self._cs_re.finditer(text):
                sid = self._cs_lookup.get(m.group(0))
                if sid:
                    found.add(sid)
        for pat, sid in self._ctx_patterns:
            if pat.search(text):
                found.add(sid)
        return found

    def extract_batch(self, texts, progress_every: int = 0) -> list[set[str]]:
        """Extract over a corpus. Separate from extract_from_text only so that a
        long ingest run can report progress."""
        out: list[set[str]] = []
        for i, t in enumerate(texts, 1):
            out.append(self.extract_from_text(t if isinstance(t, str) else ""))
            if progress_every and i % progress_every == 0:
                print(f"    extracted {i:,} documents", flush=True)
        return out

    def normalize(self, raw: str) -> str | None:
        """Resolve a declared skill string (survey multi-select) to a skill_id."""
        if not raw:
            return None
        raw = raw.strip()
        if raw in DROP_EXACT:
            return None
        sid = _slug(raw)
        if sid in self.skills:
            return sid
        return self._alias_to_id.get(raw.lower())

    # -- rarity -------------------------------------------------------------

    def compute_idf(self, job_skill_sets: list[set[str]]) -> None:
        """IDF over the job corpus -- the shared weighting behind `skill_match` and
        behind b_j. It is no longer used in theta_u, because on the user side the
        rarity sum reads as how many survey boxes were ticked.

        A skill no employer asks for gets idf = 0 deliberately -- knowing something
        the market does not demand should not raise a candidate's measured level.
        """
        n = max(len(job_skill_sets), 1)
        df = Counter()
        for s in job_skill_sets:
            df.update(s)
        for sid, sk in self.skills.items():
            d = df.get(sid, 0)
            sk.doc_freq = d
            sk.idf = math.log(n / d) if d > 0 else 0.0

    def idf(self, skill_id: str) -> float:
        s = self.skills.get(skill_id)
        return s.idf if s else 0.0

    # -- similarity ---------------------------------------------------------

    def relatedness(self, a: str, b: str, sibling_credit: float = 0.6) -> float:
        """1.0 identical, `sibling_credit` for same parent, else 0.0."""
        if a == b:
            return 1.0
        sa, sb = self.skills.get(a), self.skills.get(b)
        if sa and sb and sa.parent_skill_id and sa.parent_skill_id == sb.parent_skill_id:
            return sibling_credit
        return 0.0

    def is_technical_posting(self, skill_ids: set[str]) -> bool:
        return len(skill_ids) >= MIN_TECH_SKILLS

    # -- persistence --------------------------------------------------------

    def to_records(self) -> list[dict]:
        return [{
            "skill_id": s.skill_id, "canonical_name": s.canonical_name,
            "category": s.category, "aliases": json.dumps(s.aliases),
            "parent_skill_id": s.parent_skill_id, "idf": round(s.idf, 6),
            "doc_freq": s.doc_freq,
        } for s in self.skills.values()]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_records(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "SkillTaxonomy":
        recs = json.loads(Path(path).read_text())
        return cls([Skill(
            skill_id=r["skill_id"], canonical_name=r["canonical_name"],
            category=r["category"], aliases=json.loads(r["aliases"]),
            parent_skill_id=r["parent_skill_id"], idf=r["idf"],
            doc_freq=r["doc_freq"],
        ) for r in recs])

    def __len__(self) -> int:
        return len(self.skills)


# ---------------------------------------------------------------------------
# CLI: build the taxonomy, extract job skills, compute IDF, cache to disk
# ---------------------------------------------------------------------------

DEFAULT_SURVEY = "data/raw/so_survey/so_2026.csv"
DEFAULT_POSTINGS = "data/raw/linkedin/archive/postings.csv"
OUT_TAXONOMY = "data/processed/taxonomy.json"
OUT_JOB_SKILLS = "data/processed/job_skills.parquet"


def build_all(survey_csv: str = DEFAULT_SURVEY,
              postings_csv: str = DEFAULT_POSTINGS,
              sample: int | None = None,
              verbose: bool = True):
    """Build the taxonomy, extract skills from every posting, and fit IDF.

    Returns (taxonomy, DataFrame[job_id, skill_id, n_skills_in_job]).
    """
    import pandas as pd

    tax = SkillTaxonomy.from_survey(survey_csv)
    if verbose:
        print(f"[taxonomy] {len(tax)} canonical skills from survey vocabulary")

    usecols = ["job_id", "title", "description"]
    post = pd.read_csv(postings_csv, low_memory=False, usecols=usecols,
                       nrows=sample)
    post = post[post["description"].notna()].reset_index(drop=True)
    if verbose:
        print(f"[taxonomy] extracting over {len(post):,} postings ...")

    sets = tax.extract_batch(post["description"].tolist(),
                             progress_every=25_000 if verbose else 0)
    post["skill_ids"] = sets
    post["n_skills"] = [len(s) for s in sets]

    tech = post[post["n_skills"] >= MIN_TECH_SKILLS]
    tax.compute_idf(tech["skill_ids"].tolist())
    if verbose:
        print(f"[taxonomy] technical postings: {len(tech):,} / {len(post):,} "
              f"({len(tech)/len(post):.1%})")
        demanded = sum(1 for s in tax.skills.values() if s.doc_freq > 0)
        print(f"[taxonomy] skills demanded by >=1 posting: {demanded}/{len(tax)}")

    rows = [{"job_id": jid, "skill_id": sid}
            for jid, st in zip(tech["job_id"], tech["skill_ids"]) for sid in st]
    job_skills = pd.DataFrame(rows)
    return tax, job_skills, tech[["job_id", "title", "n_skills"]]


if __name__ == "__main__":
    import argparse
    import pandas as pd

    ap = argparse.ArgumentParser(description="Build skill taxonomy and job skills")
    ap.add_argument("--survey", default=DEFAULT_SURVEY)
    ap.add_argument("--postings", default=DEFAULT_POSTINGS)
    ap.add_argument("--sample", type=int, default=None,
                    help="limit postings for a fast iteration loop")
    args = ap.parse_args()

    tax, job_skills, tech = build_all(args.survey, args.postings, args.sample)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    tax.save(OUT_TAXONOMY)
    job_skills.to_parquet(OUT_JOB_SKILLS, index=False)
    print(f"\n[taxonomy] wrote {OUT_TAXONOMY}  ({len(tax)} skills)")
    print(f"[taxonomy] wrote {OUT_JOB_SKILLS}  ({len(job_skills):,} job-skill edges)")

    print("\n--- most demanded (low idf = common) ---")
    for s in sorted(tax.skills.values(), key=lambda s: -s.doc_freq)[:10]:
        print(f"  {s.canonical_name:<28} df={s.doc_freq:>6,}  idf={s.idf:.3f}")
    print("\n--- scarce but demanded (high idf, df>30) ---")
    scarce = [s for s in tax.skills.values() if s.doc_freq > 30]
    for s in sorted(scarce, key=lambda s: -s.idf)[:10]:
        print(f"  {s.canonical_name:<28} df={s.doc_freq:>6,}  idf={s.idf:.3f}")
