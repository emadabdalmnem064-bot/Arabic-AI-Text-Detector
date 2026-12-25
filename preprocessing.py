"""Importable NLP functions shared by training and inference."""
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import FunctionTransformer

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
ARABIC_WORDS = re.compile(r"[ء-غف-ي]+")
TRANSLATION = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ـ": ""})
MIN_ARABIC_WORDS = 15


def normalize_arabic(text):
    """Normalize the text for TF-IDF; retain stop words and punctuation."""
    text = unicodedata.normalize("NFKC", str(text))
    text = DIACRITICS.sub("", text).translate(TRANSLATION)
    return " ".join(text.lower().split())


def tokenize_arabic(text):
    return ARABIC_WORDS.findall(normalize_arabic(text))


def duplicate_key(text):
    """Catch normalized exact duplicates, even if punctuation differs."""
    return re.sub(r"[\W_]+", " ", normalize_arabic(text)).strip()


def stylometric_features(texts):
    """Non-negative style indicators, measured on raw text where possible."""
    rows = []
    for text in texts:
        text = str(text)
        words = tokenize_arabic(text)
        n = len(words)
        chars = max(len(text), 1)
        rows.append([
            len(set(words)) / max(n, 1),                      # Type-token ratio
            min(sum(map(len, words)) / max(n, 1), 20) / 20,  # Avg word length
            sum(c.isalpha() for c in text) / chars,
            sum(unicodedata.category(c).startswith("P") for c in text) / chars,
            sum(c.isdigit() for c in text) / chars,
            sum(c.isspace() for c in text) / chars,
            len(DIACRITICS.findall(text)) / chars,
            min(np.log1p(n) / 10, 1.0),                       # Text length
        ])
    return csr_matrix(np.asarray(rows, dtype=np.float32).reshape(-1, 8))


def build_features():
    """One shared sparse representation for all four classifiers."""
    return FeatureUnion([
        ("word", TfidfVectorizer(
            preprocessor=normalize_arabic, token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2), max_features=15000, min_df=2, sublinear_tf=True,
            dtype=np.float32)),
        ("char", TfidfVectorizer(
            preprocessor=normalize_arabic, analyzer="char_wb",
            ngram_range=(3, 5), max_features=15000, min_df=2, sublinear_tf=True,
            dtype=np.float32)),
        ("style", FunctionTransformer(stylometric_features, validate=False)),
    ], transformer_weights={"word": 1.0, "char": 1.0, "style": 0.25}, n_jobs=1)
