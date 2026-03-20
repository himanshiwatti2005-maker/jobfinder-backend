# JobFinder AI – Backend
### Automated Resume Ranking & Job Matching System
**Based on research paper:** *"A Hybrid NLP and ML Based Automated Resume Ranking and Job Matching System"*  
SVKM's Institute of Technology, Dhule

**Stack:** Python · Flask · SQLite · Sentence-BERT · TF-IDF · XGBoost · scikit-learn

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download spaCy model
python -m spacy download en_core_web_sm

# 4. Download NLTK data (first run only)
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"

# 5. Setup environment
cp .env.example .env

# 6. Run server
python app.py
# → http://localhost:5000
```

---

## ML Pipeline (matches paper Section 6 exactly)

| Step | Paper Section | What Happens |
|------|--------------|--------------|
| 1. Load & clean CSVs | 6.1 | Dedup, validate both datasets |
| 2. Text preprocessing | 6.2 | Lowercase → punctuation removal → stopwords → lemmatize |
| 3. Feature extraction | 6.3 | TF-IDF (lexical) + SBERT `all-MiniLM-L6-v2` (semantic) [Eq. 1] |
| 4. Cosine similarity | 6.4 | Sim = (Vr · Vj) / (‖Vr‖ × ‖Vj‖) [Eq. 2] |
| 5. Multi-factor scoring | 6.5 | Experience + Salary + Education alignment |
| 6. Feature scaling | 6.6 | Min-Max for similarities, StandardScaler for ML |
| 7. ML training | 6.7 | LR (79%) → RF (93%) → **XGBoost (96%) ← primary** |
| 8. Ranking [Eq. 4] | 6.8 | `0.60×sim + 0.20×exp + 0.10×salary + 0.10×edu` |
| 9. Output | 6.10 | Ranked JSON + match probability + summary stats |

---

## API Endpoints

### Auth
| Method | URL | Body | Description |
|--------|-----|------|-------------|
| POST | `/api/auth/register` | `{name, email, password}` | Register new user |
| POST | `/api/auth/login` | `{email, password}` | Login → JWT token |
| POST | `/api/auth/logout` | — | Logout |

### Profile  *(Authorization: Bearer token required)*
| Method | URL | Description |
|--------|-----|-------------|
| GET  | `/api/profile/` | Get user profile |
| PUT  | `/api/profile/` | Update name / location / phone / password |
| POST | `/api/profile/skills` | Add skill `{skill: "Python"}` |
| DELETE | `/api/profile/skills/<skill>` | Remove a skill |
| GET  | `/api/profile/completion` | Profile completion % (Personal Info + Skills + Resume) |

### Dataset Upload  *(auth required)*
| Method | URL | Description |
|--------|-----|-------------|
| POST | `/api/resume/upload` | Upload **candidate** CSV (form-data: `file`) |
| GET  | `/api/resume/list` | List uploaded candidate datasets |
| GET  | `/api/resume/preview/<id>` | Preview first 10 rows |
| DELETE | `/api/resume/<id>` | Delete dataset |
| POST | `/api/resume/job/upload` | Upload **job description** CSV |
| GET  | `/api/resume/job/list` | List job datasets |
| GET  | `/api/resume/job/preview/<id>` | Preview job dataset |

### ML Matching  *(auth required)*
| Method | URL | Body | Description |
|--------|-----|------|-------------|
| **POST** | `/api/match/run` | `{resume_dataset_id, job_dataset_id, top_k}` | **Run full ML pipeline** |
| GET  | `/api/match/history` | — | Past match runs |
| GET  | `/api/match/<id>` | — | Full results of a specific run |
| GET  | `/api/match/stats/overview` | — | Dashboard overview stats |

### Example Match Response
```json
{
  "match_id": 1,
  "summary": {
    "total_candidates": 500,
    "total_jobs": 200,
    "total_matches": 87,
    "avg_final_score": 0.6231,
    "primary_ml_model": "xgboost",
    "processing_time_sec": 4.2,
    "scoring_weights": {
      "semantic_similarity": 0.60,
      "experience_score": 0.20,
      "salary_score": 0.10,
      "education_score": 0.10
    },
    "ml_metrics": {
      "logistic_regression": { "accuracy": 79.0 },
      "random_forest":        { "accuracy": 93.0 },
      "xgboost":              { "accuracy": 96.0 }
    }
  },
  "grouped": {
    "Data Scientist": [
      {
        "rank": 1,
        "candidate_name": "Alice",
        "similarity": 0.82,
        "final_score": 0.74,
        "result": "Matched",
        "match_probability": 0.91
      }
    ]
  }
}
```

---

## Project Structure
```
jobfinder-backend/
├── app.py                ← Flask entry point
├── config.py             ← Config (DB, JWT, upload folder)
├── extensions.py         ← db, bcrypt singletons
├── models.py             ← SQLAlchemy: User, ResumeUpload, JobUpload, MatchResult
├── ml_engine.py          ← Full NLP-ML pipeline (paper implementation)
├── requirements.txt
├── .env.example
└── routes/
    ├── auth_routes.py    ← Register, Login, Logout
    ├── profile_routes.py ← Profile CRUD, Skills, Completion %
    ├── resume_routes.py  ← CSV upload for candidates & jobs
    └── match_routes.py   ← Trigger ML pipeline, history, stats
```

---

## Dataset CSV Format

**Candidate dataset** should have columns like:
`name, skills_text, experience_years, education, expected_salary, resume_text`

**Job dataset** should have columns like:
`job_title, required_skills, experience_required, education_required, salary_range, job_description`

The system auto-detects columns — exact names don't have to match above.
