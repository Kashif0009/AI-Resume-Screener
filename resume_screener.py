"""
╔══════════════════════════════════════════════════════════════════╗
║         ML Resume Screening System — Production Module           ║
║         resume_screener.py                                        ║
╠══════════════════════════════════════════════════════════════════╣
║  Author  : ML Engineer Portfolio Project                         ║
║  Version : 1.0.0                                                 ║
║  License : MIT                                                   ║
╠══════════════════════════════════════════════════════════════════╣
║  Description:                                                    ║
║  Standalone, import-ready module that implements the full        ║
║  ML resume screening pipeline.  Can be plugged directly          ║
║  into Streamlit, FastAPI, or any Python application.             ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ── Standard Library ──────────────────────────────────────────────
import os
import re
import json
import logging
import string
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Third-Party ───────────────────────────────────────────────────
import joblib
import numpy as np
import pandas as pd

# PDF
import pdfplumber

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import spacy

# Gensim
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

# Scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
)

# ── Setup ─────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ResumeScreener")

# NLTK resource download
for resource in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                 "omw-1.4", "punkt_tab"]:
    nltk.download(resource, quiet=True)

# ── Constants ─────────────────────────────────────────────────────
RANDOM_STATE = 42
MODEL_DIR    = Path("models")
OUTPUT_DIR   = Path("outputs")
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURE_COLS: List[str] = [
    "tfidf_similarity",
    "w2v_similarity",
    "skill_match_ratio",
    "skills_count_resume",
    "skills_count_jd",
    "experience_overlap",
    "education_match",
]

# ── Skill Taxonomy ────────────────────────────────────────────────
SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "scala", "r", "c++", "c#", "go", "rust",
        "javascript", "typescript", "sql", "bash", "shell", "julia",
    ],
    "Machine Learning": [
        "machine learning", "deep learning", "neural network", "nlp",
        "natural language processing", "computer vision", "reinforcement learning",
        "supervised learning", "unsupervised learning", "transfer learning",
        "random forest", "xgboost", "lightgbm", "gradient boosting",
        "svm", "logistic regression", "linear regression", "k-means",
        "clustering", "classification", "regression", "feature engineering",
    ],
    "ML Frameworks": [
        "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn",
        "hugging face", "transformers", "fastai", "mxnet", "jax",
    ],
    "Data Engineering": [
        "spark", "hadoop", "kafka", "airflow", "dbt", "databricks",
        "etl", "pipeline", "data warehouse", "data lake", "flink",
        "hive", "hdfs", "presto", "dask", "ray",
    ],
    "Databases": [
        "mysql", "postgresql", "mongodb", "redis", "cassandra",
        "elasticsearch", "sqlite", "oracle", "sql server", "bigquery",
        "snowflake", "redshift", "dynamodb",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
        "ci/cd", "jenkins", "terraform", "ansible", "mlflow", "kubeflow",
        "mlops", "sagemaker", "vertex ai", "azure ml",
    ],
    "Data Analysis & BI": [
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
        "tableau", "power bi", "excel", "statistics", "hypothesis testing",
        "a/b testing", "data visualization", "exploratory data analysis", "eda",
    ],
    "NLP & Text": [
        "nltk", "spacy", "gensim", "bert", "gpt", "word2vec", "tfidf",
        "tokenization", "lemmatization", "stemming", "named entity recognition",
        "ner", "sentiment analysis", "text classification", "summarization",
    ],
    "Soft Skills": [
        "communication", "teamwork", "leadership", "problem solving",
        "agile", "scrum", "project management", "research", "collaboration",
        "presentation", "mentoring", "analytical thinking",
    ],
}

ALL_SKILLS: List[str] = [
    skill for skills in SKILL_TAXONOMY.values() for skill in skills
]


# ══════════════════════════════════════════════════════════════════
# MODULE 1 — TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    """
    Extract raw text from a PDF or TXT file.

    Parameters
    ----------
    file_path : str
        Path to the file (PDF or TXT/MD).

    Returns
    -------
    str
        Extracted text.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the format is unsupported or extraction yields nothing.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext  = path.suffix.lower()
    text = ""

    if ext == ".pdf":
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                else:
                    words = page.extract_words()
                    text += " ".join(w["text"] for w in words) + "\n"

    elif ext in (".txt", ".md"):
        with open(str(path), "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    else:
        raise ValueError(f"Unsupported format: {ext}. Use PDF or TXT.")

    if not text.strip():
        raise ValueError(f"No text extracted from: {file_path}")

    logger.info("extract_text: %d chars from '%s'", len(text), path.name)
    return text.strip()


# ══════════════════════════════════════════════════════════════════
# MODULE 2 — TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════════

# Lazy-load heavy NLP objects on first use
_nlp: Optional[spacy.language.Language] = None
_lemmatizer = WordNetLemmatizer()
_stop_words  = set(stopwords.words("english")) - {"not", "no", "nor", "never"}


def _get_nlp() -> spacy.language.Language:
    """Lazy-load the SpaCy en_core_web_sm model."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _clean_text(text: str) -> str:
    """Remove URLs, emails, phone numbers, and normalise whitespace."""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-().]{7,}\d", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s\-+#/]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_text(
    text: str,
    use_spacy: bool = True,
    return_tokens: bool = False,
) -> "str | List[str]":
    """
    Full NLP preprocessing pipeline.

    Steps
    -----
    1. Lowercase
    2. Noise removal (URLs, emails, phones)
    3. Punctuation stripping
    4. Stopword removal
    5. Lemmatisation (SpaCy preferred; NLTK fallback)

    Parameters
    ----------
    text          : Raw input string.
    use_spacy     : Use SpaCy for POS-aware lemmatisation.
    return_tokens : Return token list instead of joined string.

    Returns
    -------
    str | List[str]
    """
    if not text or not isinstance(text, str):
        return [] if return_tokens else ""

    text = text.lower()
    text = _clean_text(text)

    if use_spacy:
        doc = _get_nlp()(text[:1_000_000])
        tokens = [
            token.lemma_
            for token in doc
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_) > 1
                and token.lemma_ not in _stop_words
            )
        ]
    else:
        tokens_raw = word_tokenize(text)
        tokens = [
            _lemmatizer.lemmatize(t)
            for t in tokens_raw
            if t not in _stop_words
            and t not in string.punctuation
            and len(t) > 1
        ]

    return tokens if return_tokens else " ".join(tokens)


def extract_skills_from_text(text: str) -> Dict[str, List[str]]:
    """
    Extract skills from text using SKILL_TAXONOMY.

    Parameters
    ----------
    text : Raw text string.

    Returns
    -------
    Dict[str, List[str]]
        {category: [matched_skills]}
    """
    text_lower = text.lower()
    found: Dict[str, List[str]] = {}
    for category, skills in SKILL_TAXONOMY.items():
        matched = [
            skill for skill in skills
            if re.search(r"\b" + re.escape(skill) + r"\b", text_lower)
        ]
        if matched:
            found[category] = matched
    return found


# ══════════════════════════════════════════════════════════════════
# MODULE 3 — VECTORISATION: TF-IDF
# ══════════════════════════════════════════════════════════════════

def create_tfidf_vectors(
    resume_text: str,
    jd_text: str,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """
    Build TF-IDF feature vectors for resume and JD.

    Parameters
    ----------
    resume_text  : Preprocessed resume string.
    jd_text      : Preprocessed JD string.
    max_features : Vocabulary cap.
    ngram_range  : N-gram range.

    Returns
    -------
    (resume_vec, jd_vec, fitted_vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
        analyzer="word",
    )
    matrix        = vectorizer.fit_transform([resume_text, jd_text])
    resume_vector = matrix[0]
    jd_vector     = matrix[1]
    logger.info("TF-IDF vocab size: %d", len(vectorizer.vocabulary_))
    return resume_vector, jd_vector, vectorizer


# ══════════════════════════════════════════════════════════════════
# MODULE 4 — VECTORISATION: WORD2VEC
# ══════════════════════════════════════════════════════════════════

def train_word2vec(
    corpus: List[str],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    epochs: int = 100,
    sg: int = 1,
) -> Word2Vec:
    """
    Train a Gensim Word2Vec model on a text corpus.

    Parameters
    ----------
    corpus      : List of preprocessed text strings.
    vector_size : Embedding dimensionality.
    window      : Context window size.
    min_count   : Minimum word frequency.
    epochs      : Training iterations.
    sg          : 1=Skip-Gram, 0=CBOW.

    Returns
    -------
    Word2Vec
        Trained model.
    """
    sentences = [simple_preprocess(doc) for doc in corpus if doc.strip()]
    if not sentences:
        raise ValueError("Empty corpus after preprocessing.")
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=4,
        sg=sg,
        epochs=epochs,
        seed=RANDOM_STATE,
    )
    logger.info(
        "Word2Vec: %d docs, vocab=%d, dim=%d",
        len(sentences), len(model.wv), vector_size,
    )
    return model


def get_document_vector(tokens: List[str], model: Word2Vec) -> np.ndarray:
    """
    Compute a mean-pooled document embedding from word vectors.

    Out-of-vocabulary tokens are skipped.

    Parameters
    ----------
    tokens : List of word tokens.
    model  : Trained Word2Vec model.

    Returns
    -------
    np.ndarray of shape (vector_size,)
    """
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)


# ══════════════════════════════════════════════════════════════════
# MODULE 5 — SIMILARITY & ATS SCORING
# ══════════════════════════════════════════════════════════════════

def calculate_similarity(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
) -> float:
    """
    Cosine similarity between two document vectors.

    Accepts both dense numpy arrays and sparse scipy matrices.

    Parameters
    ----------
    vec_a, vec_b : Feature vectors.

    Returns
    -------
    float in [0.0, 1.0]
    """
    import scipy.sparse as sp
    if sp.issparse(vec_a):
        score = cosine_similarity(vec_a, vec_b)[0][0]
    else:
        score = cosine_similarity(
            vec_a.reshape(1, -1), vec_b.reshape(1, -1)
        )[0][0]
    return float(np.clip(score, 0.0, 1.0))


def compute_ats_score(
    tfidf_sim: float,
    w2v_sim: float,
    skill_match_ratio: float,
    weights: Tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> float:
    """
    Weighted ATS Match Score.

    Formula: score = w1·tfidf + w2·w2v + w3·skill_match   (×100)

    Parameters
    ----------
    tfidf_sim         : TF-IDF cosine sim [0,1].
    w2v_sim           : Word2Vec cosine sim [0,1].
    skill_match_ratio : Skill coverage [0,1].
    weights           : (w_tfidf, w_w2v, w_skill), must sum to 1.

    Returns
    -------
    float in [0.0, 100.0]
    """
    w1, w2, w3 = weights
    assert abs(w1 + w2 + w3 - 1.0) < 1e-6, "Weights must sum to 1."
    return round((w1 * tfidf_sim + w2 * w2v_sim + w3 * skill_match_ratio) * 100, 2)


# ══════════════════════════════════════════════════════════════════
# MODULE 6 — SKILL GAP ANALYSIS
# ══════════════════════════════════════════════════════════════════

def generate_skill_gap(
    resume_skills: Dict[str, List[str]],
    jd_skills: Dict[str, List[str]],
) -> Dict:
    """
    Compute skill gap between resume and job description.

    Parameters
    ----------
    resume_skills : {category: [skills]} from resume.
    jd_skills     : {category: [skills]} from JD.

    Returns
    -------
    Dict with keys:
        matching_skills    : List[str]
        missing_skills     : List[str]
        extra_skills       : List[str]
        match_ratio        : float [0,1]
        category_breakdown : Dict per category
    """
    resume_flat = {s for v in resume_skills.values() for s in v}
    jd_flat     = {s for v in jd_skills.values()     for s in v}

    matching = sorted(resume_flat & jd_flat)
    missing  = sorted(jd_flat - resume_flat)
    extra    = sorted(resume_flat - jd_flat)
    ratio    = len(matching) / len(jd_flat) if jd_flat else 0.0

    breakdown = {}
    for cat in set(resume_skills) | set(jd_skills):
        r = set(resume_skills.get(cat, []))
        j = set(jd_skills.get(cat, []))
        breakdown[cat] = {
            "required" : sorted(j),
            "matched"  : sorted(r & j),
            "missing"  : sorted(j - r),
            "match_pct": round(len(r & j) / len(j) * 100, 1) if j else 100.0,
        }

    return {
        "matching_skills"   : matching,
        "missing_skills"    : missing,
        "extra_skills"      : extra,
        "match_ratio"       : round(ratio, 4),
        "category_breakdown": breakdown,
    }


# ══════════════════════════════════════════════════════════════════
# MODULE 7 — RANDOM FOREST CLASSIFIER
# ══════════════════════════════════════════════════════════════════

def generate_synthetic_training_data(
    n_samples: int = 600,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate synthetic labelled training data for the RF classifier.

    Replace with real labelled resume–JD pairs in production.

    Returns
    -------
    pd.DataFrame with FEATURE_COLS + 'selected' column.
    """
    rng   = np.random.RandomState(random_state)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos

    pos = pd.DataFrame({
        "tfidf_similarity"   : rng.beta(7, 2, n_pos),
        "w2v_similarity"     : rng.beta(6, 2, n_pos),
        "skill_match_ratio"  : rng.beta(8, 2, n_pos),
        "skills_count_resume": rng.randint(8, 25, n_pos).astype(float),
        "skills_count_jd"    : rng.randint(5, 15, n_pos).astype(float),
        "experience_overlap" : rng.beta(6, 3, n_pos),
        "education_match"    : rng.choice([0.5, 0.75, 1.0], n_pos, p=[0.1, 0.3, 0.6]),
        "selected": 1,
    })
    neg = pd.DataFrame({
        "tfidf_similarity"   : rng.beta(2, 7, n_neg),
        "w2v_similarity"     : rng.beta(2, 6, n_neg),
        "skill_match_ratio"  : rng.beta(2, 8, n_neg),
        "skills_count_resume": rng.randint(1, 10, n_neg).astype(float),
        "skills_count_jd"    : rng.randint(5, 15, n_neg).astype(float),
        "experience_overlap" : rng.beta(2, 7, n_neg),
        "education_match"    : rng.choice([0.0, 0.25, 0.5], n_neg, p=[0.4, 0.4, 0.2]),
        "selected": 0,
    })

    return (
        pd.concat([pos, neg], ignore_index=True)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )


def train_random_forest(
    df: pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLS,
    save_path: Optional[str] = None,
) -> Tuple[RandomForestClassifier, Dict]:
    """
    Train and evaluate a Random Forest classifier.

    Parameters
    ----------
    df           : DataFrame with feature columns + 'selected' label.
    feature_cols : Names of input features.
    save_path    : Optional path to save the trained model (joblib).

    Returns
    -------
    (RandomForestClassifier, metrics_dict)
    """
    X = df[feature_cols].values
    y = df["selected"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_acc  = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    metrics = {
        "accuracy"           : accuracy_score(y_test, y_pred),
        "roc_auc"            : roc_auc_score(y_test, y_proba),
        "cv_mean"            : cv_acc.mean(),
        "cv_std"             : cv_acc.std(),
        "report"             : classification_report(y_test, y_pred, output_dict=True),
        "conf_matrix"        : confusion_matrix(y_test, y_pred),
        "feature_importances": dict(zip(feature_cols, clf.feature_importances_)),
        "y_test"             : y_test,
        "y_proba"            : y_proba,
    }

    logger.info(
        "RF trained | accuracy=%.4f | roc_auc=%.4f | cv=%.4f±%.4f",
        metrics["accuracy"], metrics["roc_auc"],
        metrics["cv_mean"], metrics["cv_std"],
    )

    if save_path:
        joblib.dump(clf, save_path)
        logger.info("Model saved → %s", save_path)

    return clf, metrics


# ══════════════════════════════════════════════════════════════════
# MODULE 8 — CANDIDATE PREDICTION
# ══════════════════════════════════════════════════════════════════

def predict_candidate(
    model: RandomForestClassifier,
    feature_vector: Dict[str, float],
) -> Dict:
    """
    Predict hire / no-hire for a candidate.

    Parameters
    ----------
    model          : Trained RandomForestClassifier.
    feature_vector : Dict keyed by FEATURE_COLS.

    Returns
    -------
    Dict:
        prediction   : 'SELECTED' | 'NOT SELECTED'
        label        : 1 | 0
        confidence   : float (%)
        hire_proba   : float (%)
        reject_proba : float (%)
    """
    X      = np.array([[feature_vector[col] for col in FEATURE_COLS]])
    proba  = model.predict_proba(X)[0]
    label  = int(model.predict(X)[0])
    return {
        "prediction"  : "✅ SELECTED" if label == 1 else "❌ NOT SELECTED",
        "label"       : label,
        "confidence"  : round(float(max(proba)) * 100, 2),
        "hire_proba"  : round(float(proba[1]) * 100, 2),
        "reject_proba": round(float(proba[0]) * 100, 2),
    }


# ══════════════════════════════════════════════════════════════════
# MODULE 9 — FULL PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════

class ResumeScreener:
    """
    High-level class wrapping the full ML screening pipeline.

    Usage
    -----
    >>> screener = ResumeScreener()
    >>> screener.train()
    >>> result = screener.screen("resume.pdf", "jd.pdf")
    >>> print(result["ats_score"])

    Designed to be imported by Streamlit / FastAPI applications.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_training_samples: int = 600,
    ) -> None:
        self.model: Optional[RandomForestClassifier] = None
        self.metrics: Optional[Dict] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.w2v_model: Optional[Word2Vec] = None
        self._n_train = n_training_samples

        if model_path and Path(model_path).exists():
            self.load_model(model_path)
            logger.info("Model loaded from %s", model_path)

    # ── Training ──────────────────────────────────────────────────

    def train(
        self,
        df: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None,
    ) -> "ResumeScreener":
        """Train the Random Forest classifier."""
        if df is None:
            df = generate_synthetic_training_data(self._n_train)
        self.model, self.metrics = train_random_forest(df, save_path=save_path)
        return self

    # ── Persistence ───────────────────────────────────────────────

    def save_model(self, path: str) -> None:
        """Serialise trained model to disk."""
        joblib.dump(self.model, path)

    def load_model(self, path: str) -> None:
        """Load a previously saved model from disk."""
        self.model = joblib.load(path)

    # ── Screening ─────────────────────────────────────────────────

    def screen(
        self,
        resume_path: str,
        jd_path: str,
        candidate_name: str = "Candidate",
    ) -> Dict:
        """
        Run end-to-end screening for a single candidate.

        Parameters
        ----------
        resume_path    : Path to resume file (PDF or TXT).
        jd_path        : Path to JD file (PDF or TXT).
        candidate_name : Label for reporting.

        Returns
        -------
        Dict with all screening outputs.
        """
        if self.model is None:
            logger.warning("Model not trained — running auto-train with synthetic data.")
            self.train()

        # 1. Extract
        resume_raw = extract_text(resume_path)
        jd_raw     = extract_text(jd_path)

        # 2. Preprocess
        resume_clean  = preprocess_text(resume_raw)
        jd_clean      = preprocess_text(jd_raw)
        resume_tokens = preprocess_text(resume_raw, return_tokens=True)
        jd_tokens     = preprocess_text(jd_raw,     return_tokens=True)

        # 3. Skills
        resume_skills = extract_skills_from_text(resume_raw)
        jd_skills     = extract_skills_from_text(jd_raw)
        r_count = sum(len(v) for v in resume_skills.values())
        j_count = sum(len(v) for v in jd_skills.values())

        # 4. TF-IDF
        rv_tfidf, jv_tfidf, self.tfidf_vectorizer = create_tfidf_vectors(
            resume_clean, jd_clean,
        )

        # 5. Word2Vec
        self.w2v_model = train_word2vec([resume_clean, jd_clean])
        rv_w2v = get_document_vector(resume_tokens, self.w2v_model)
        jv_w2v = get_document_vector(jd_tokens,     self.w2v_model)

        # 6. Similarity
        tfidf_sim = calculate_similarity(rv_tfidf, jv_tfidf)
        w2v_sim   = calculate_similarity(rv_w2v,   jv_w2v)

        # 7. Skill Gap
        skill_gap = generate_skill_gap(resume_skills, jd_skills)

        # 8. ATS Score
        ats_score = compute_ats_score(tfidf_sim, w2v_sim, skill_gap["match_ratio"])

        # 9. Prediction
        feature_vector = {
            "tfidf_similarity"   : tfidf_sim,
            "w2v_similarity"     : w2v_sim,
            "skill_match_ratio"  : skill_gap["match_ratio"],
            "skills_count_resume": float(r_count),
            "skills_count_jd"    : float(j_count),
            "experience_overlap" : min(tfidf_sim + 0.1, 1.0),
            "education_match"    : 0.75,
        }
        prediction = predict_candidate(self.model, feature_vector)

        return {
            "candidate_name"  : candidate_name,
            "ats_score"       : ats_score,
            "tfidf_similarity": round(tfidf_sim * 100, 2),
            "w2v_similarity"  : round(w2v_sim * 100, 2),
            "skill_gap"       : skill_gap,
            "prediction"      : prediction,
            "resume_skills"   : resume_skills,
            "jd_skills"       : jd_skills,
        }

    def batch_screen(
        self,
        resume_paths: List[str],
        jd_path: str,
        candidate_names: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Screen multiple resumes against one JD.

        Returns a ranked DataFrame sorted by ATS score (descending).
        """
        if candidate_names is None:
            candidate_names = [Path(p).stem for p in resume_paths]

        records = []
        for path, name in zip(resume_paths, candidate_names):
            try:
                r = self.screen(path, jd_path, name)
                records.append({
                    "Candidate"        : name,
                    "ATS Score (%)"    : r["ats_score"],
                    "TF-IDF (%)"       : r["tfidf_similarity"],
                    "W2V (%)"          : r["w2v_similarity"],
                    "Skill Match (%)"  : round(r["skill_gap"]["match_ratio"] * 100, 1),
                    "Matching Skills"  : len(r["skill_gap"]["matching_skills"]),
                    "Missing Skills"   : len(r["skill_gap"]["missing_skills"]),
                    "Decision"         : r["prediction"]["prediction"],
                    "Confidence (%)"   : r["prediction"]["confidence"],
                })
            except Exception as exc:
                logger.error("Error screening %s: %s", name, exc)

        return (
            pd.DataFrame(records)
            .sort_values("ATS Score (%)", ascending=False)
            .reset_index(drop=True)
        )


# ══════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def main():
    """
    Command-line interface for the resume screener.

    Usage
    -----
    python resume_screener.py --resume resume.pdf --jd jd.txt --name "Alice"
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="ML Resume Screening System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--resume", required=True, help="Path to resume (PDF/TXT)")
    parser.add_argument("--jd",     required=True, help="Path to JD (PDF/TXT)")
    parser.add_argument("--name",   default="Candidate", help="Candidate name")
    parser.add_argument("--model",  default=None, help="Path to saved RF model (.joblib)")
    parser.add_argument("--output", default="outputs/result.json", help="Output JSON path")
    args = parser.parse_args()

    screener = ResumeScreener(model_path=args.model)
    if screener.model is None:
        print("Training model on synthetic data...")
        screener.train(
            save_path=str(MODEL_DIR / "random_forest_screener.joblib")
        )

    print(f"\nScreening {args.name}...")
    result = screener.screen(args.resume, args.jd, args.name)

    # Print summary
    print("\n" + "=" * 55)
    print("  SCREENING RESULTS")
    print("=" * 55)
    print(f"  Candidate    : {result['candidate_name']}")
    print(f"  ATS Score    : {result['ats_score']:.1f}%")
    print(f"  TF-IDF Match : {result['tfidf_similarity']:.1f}%")
    print(f"  W2V Match    : {result['w2v_similarity']:.1f}%")
    print(f"  Skill Match  : {result['skill_gap']['match_ratio']*100:.1f}%")
    print(f"  Decision     : {result['prediction']['prediction']}")
    print(f"  Confidence   : {result['prediction']['confidence']}%")
    print("=" * 55)

    # Save JSON
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    export = {
        k: v for k, v in result.items()
        if k not in ("resume_skills", "jd_skills")
    }
    export["skill_gap"] = {
        "matching_skills" : result["skill_gap"]["matching_skills"],
        "missing_skills"  : result["skill_gap"]["missing_skills"],
        "match_ratio_pct" : round(result["skill_gap"]["match_ratio"] * 100, 2),
    }
    with open(args.output, "w") as f:
        json.dump(export, f, indent=2, default=str)
    print(f"\n  Results saved → {args.output}")


if __name__ == "__main__":
    main()
