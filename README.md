# 🎯 ML Resume Screening System

> **End-to-End ATS (Applicant Tracking System) powered by Classical Machine Learning & NLP**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📸 What It Does

This system automatically screens resumes against job descriptions using:

| Signal | Method |
|---|---|
| Keyword overlap | TF-IDF + Cosine Similarity |
| Semantic match | Word2Vec (Gensim) + Cosine Similarity |
| Skill coverage | Taxonomy-based extraction (9 categories) |
| Hire/No-hire decision | Random Forest Classifier (200 trees) |
| ATS Score | Weighted ensemble → 0–100% |

---

## 🗂️ Complete File Structure

```
ml-resume-screener/
│
├── 📓 ML_Resume_Screening_System.ipynb   ← Google Colab notebook (full pipeline)
├── 🐍 resume_screener.py                 ← Core Python module (import-ready)
├── 🌐 app.py                             ← Streamlit web application
├── 📋 requirements.txt                   ← Python dependencies
├── 📖 README.md                          ← This file
│
├── 📁 sample_data/
│   ├── sample_resume.txt                 ← Demo resume (Data Scientist profile)
│   ├── sample_jd.txt                     ← Demo job description (ML Engineer)
│   ├── resume_jane.txt                   ← Demo weak-match resume
│   └── resume_alice.txt                  ← Demo strong-match resume
│
├── 📁 models/
│   └── rf_screener.joblib                ← Saved Random Forest model (auto-created)
│
└── 📁 outputs/
    ├── ats_score_chart.png
    ├── skill_gap_chart.png
    ├── similarity_chart.png
    ├── feature_importances.png
    ├── roc_curve.png
    ├── confusion_matrix.png
    ├── full_dashboard.png
    ├── screening_results.csv
    └── screening_report.json
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Step 1 — Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/ml-resume-screener.git
cd ml-resume-screener
```

### Step 2 — Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download SpaCy Language Model
```bash
python -m spacy download en_core_web_sm
```

---

## 🌐 Running the Streamlit Web App

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 📎 How to Upload Your Resume & JD

### In the Streamlit Web App:

**Step 1** — Open the app at `http://localhost:8501`

**Step 2** — Go to the **📄 Single Screening** tab

**Step 3** — Upload your **Resume**:
- Click the **Resume upload box** (left side)
- Select your `.pdf` or `.txt` file from your computer
- Supported: multi-page PDFs, plain-text `.txt`
- File size limit: 10 MB

**Step 4** — Upload your **Job Description**:
- Click the **Job Description upload box** (right side)
- Upload `.pdf` or `.txt`
- If JD is from a website — paste it into a `.txt` file first

**Step 5** — Set your name in the **sidebar** (left panel)

**Step 6** — Click **🚀 Screen Candidate**

**Step 7** — View your results:
- ATS Score gauge
- TF-IDF / Word2Vec similarity bars
- Matching & Missing skills tags
- Hire/Not Hire decision with confidence %
- Category breakdown table
- Download JSON report

### Batch Screening (Multiple Resumes):

1. Go to the **👥 Batch Screening** tab
2. Click the resume upload box → **hold Ctrl (or Cmd on Mac)** to select multiple files
3. Upload one Job Description
4. Click **🚀 Run Batch Screening**
5. View ranked table → Download CSV

---

## 📓 Google Colab Usage

### Open in Colab:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

1. Upload `ML_Resume_Screening_System.ipynb` to Google Drive
2. Open with Google Colab
3. Run **Cell 1** to install packages (takes ~2 minutes)
4. Run **Cell 2** to import libraries
5. Run cells in order (Sections 1 → 14)
6. To upload your own files, uncomment **Cell 16** and run it

### Upload Files in Colab:
```python
# Cell 16 — uncomment and run:
from google.colab import files

print("Upload your RESUME")
resume_upload = files.upload()   # Opens file picker
resume_file   = list(resume_upload.keys())[0]

print("Upload your JD")
jd_upload = files.upload()
jd_file   = list(jd_upload.keys())[0]

results = run_screening_pipeline(
    resume_path    = resume_file,
    jd_path        = jd_file,
    candidate_name = "Your Name",
)
```

---

## 🐍 Python Module Usage

```python
from resume_screener import ResumeScreener

# Initialise & train
screener = ResumeScreener()
screener.train()

# Screen a single candidate
result = screener.screen(
    resume_path    = "path/to/resume.pdf",
    jd_path        = "path/to/jd.txt",
    candidate_name = "Alice Chen",
)

print(f"ATS Score : {result['ats_score']}%")
print(f"Decision  : {result['prediction']['prediction']}")
print(f"Matching  : {result['skill_gap']['matching_skills']}")
print(f"Missing   : {result['skill_gap']['missing_skills']}")
```

### Batch Screening:
```python
df_ranked = screener.batch_screen(
    resume_paths    = ["alice.pdf", "bob.pdf", "carol.pdf"],
    jd_path         = "senior_ml_engineer_jd.txt",
    candidate_names = ["Alice", "Bob", "Carol"],
)
print(df_ranked)
```

---

## 💻 Command-Line Interface

```bash
# Screen a single candidate
python resume_screener.py \
    --resume path/to/resume.pdf \
    --jd     path/to/jd.txt \
    --name   "Alice Chen" \
    --output outputs/alice_result.json
```

---

## 📊 Understanding ATS Score

The **ATS Score** (0–100%) is a weighted composite:

```
ATS = (0.45 × TF-IDF Similarity)
    + (0.30 × Word2Vec Similarity)
    + (0.25 × Skill Match Ratio)
    × 100
```

| Score Range | Band | Recommendation |
|---|---|---|
| 75–100% | 🟢 Strong Match | Highly recommended for interview |
| 55–74% | 🟡 Moderate Match | Worth considering |
| 0–54% | 🔴 Weak Match | Likely to be filtered |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **PDF Extraction** | pdfplumber |
| **NLP Preprocessing** | SpaCy 3.x + NLTK (lemmatisation, stopwords) |
| **TF-IDF Vectorisation** | scikit-learn TfidfVectorizer (bigrams, 5K vocab) |
| **Word Embeddings** | Gensim Word2Vec (Skip-Gram, 100-dim, 100 epochs) |
| **Similarity** | scikit-learn cosine_similarity |
| **Classifier** | RandomForestClassifier (200 trees, balanced class weight) |
| **Evaluation** | ROC-AUC, 5-fold CV, Confusion Matrix |
| **Visualisation** | Matplotlib, Seaborn, WordCloud |
| **Web UI** | Streamlit 1.28+ |
| **Persistence** | joblib, JSON, CSV |

---

## 📁 Preparing Your Files

### Resumes
- **PDF** — text-based PDFs work best. Avoid scanned image PDFs.
- **TXT** — paste your resume into a `.txt` file (UTF-8 encoding)

### Job Descriptions
- Copy the full JD text from any job portal
- Save as `.txt` file
- Or use a PDF version if available

### Tips for Best Results
- Include full skills section in resume
- Keep formatting clean in TXT files
- Use the same terminology as the JD where genuinely applicable
- Multi-page PDFs are supported

---

## 🚀 Deployment Options

### Local (Streamlit)
```bash
streamlit run app.py
```

### Streamlit Cloud (Free Hosting)
1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → select `app.py` → Deploy

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN python -m spacy download en_core_web_sm
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```
```bash
docker build -t resume-screener .
docker run -p 8501:8501 resume-screener
```

---

## 📈 Model Performance (Synthetic Data)

| Metric | Score |
|---|---|
| Test Accuracy | ~96% |
| ROC-AUC | ~0.99 |
| 5-Fold CV | ~96% ± 1% |

> ⚠️ The model is trained on synthetic data by default. For production use, replace with real labelled resume–JD pairs.

---

## 🔮 Roadmap / Next Steps

- [ ] Real labelled training dataset (replace synthetic)
- [ ] FastAPI REST endpoint (`POST /screen`)
- [ ] Resume parser for years-of-experience extraction
- [ ] Education level NER (degree detection)
- [ ] Hyperparameter tuning with Optuna
- [ ] BERT sentence embeddings (upgrade from Word2Vec)
- [ ] Multi-language support

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "Add my feature"`
4. Push: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as a **Machine Learning Engineer portfolio project**.

> Classical NLP + ML only. No LLM APIs. No external AI services.
