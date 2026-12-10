# User Manual: Adding the Real Data

The raw datasets are not included in this repository. Download them from their
original sources and place the required files at these paths:

| Dataset | Source | Required file |
|---|---|---|
| Stack Overflow Developer Survey 2026 | [Download CSV](https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_public.csv) | `data/raw/so_survey/so_2026.csv` |
| LinkedIn Job Postings | [Kaggle dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) | `data/raw/linkedin/archive/postings.csv` |
| LinkedIn company data | Included with the Kaggle download | `data/raw/linkedin/archive/companies/companies.csv` and `data/raw/linkedin/archive/companies/employee_counts.csv` |

Create the directories if needed. The LinkedIn files should retain the names and
folder structure shown above. Rename the downloaded Stack Overflow CSV to
`so_2026.csv`. Check each source's terms before sharing or
redistributing its data; do not commit raw datasets to GitHub.

From the repository root, install dependencies and build the processed data:

```bash
pip install -r requirements.txt
python3 src/schema.py
python3 src/taxonomy.py
python3 src/ingest.py
python3 src/pipeline.py
python3 src/selftest.py
```

To run the demo after processing:

```bash
python3 src/demo.py
python3 src/demo.py --cluster
```

For details about the project and results, see [README.md](README.md).
