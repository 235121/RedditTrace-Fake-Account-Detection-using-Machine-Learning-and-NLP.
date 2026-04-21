"""
utils/nlp_processing.py
========================
NLP pipeline for Reddit user text content.
Provides:
  - Text cleaning
  - TF-IDF vectorisation (fitted on training corpus)
  - Sentiment analysis (VADER)
  - Spam / toxicity signals
  - Repetition detection
"""

from __future__ import annotations
import re
import math
import string
from collections import Counter
from typing import List

# ── Inline stopwords (no internet required) ───────────────────────────────────
STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll",
    "m","o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn",
    "weren","won","wouldn","get","got","like","just","would","could","also",
    "one","two","even","back","well","make","think","know","see","go","come",
    "people","time","way","year","may","use","man","new","old","say","want",
    "give","use","find","tell","ask","seem","feel","try","leave","call",
}

# ── Spam keyword lexicon ──────────────────────────────────────────────────────
SPAM_KEYWORDS = [
    r"buy\s+now", r"click\s+here", r"limited\s+(time\s+)?offer",
    r"free\s+money", r"earn\s+\$", r"discount\s+code", r"promo\s+code",
    r"check\s+(out\s+)?my\s+profile", r"\bdm\s+me\b", r"\bfollow\s+me\b",
    r"visit\s+my\s+(site|page|channel|store)", r"make\s+money",
    r"work\s+from\s+home", r"passive\s+income", r"crypto\s+(investment|signal)",
    r"forex\s+trader", r"investment\s+opportunity", r"100\s*%\s*(profit|return)",
    r"join\s+now", r"sign\s+up\s+today", r"exclusive\s+offer",
    r"guaranteed\s+(profit|return|income)", r"no\s+risk", r"financial\s+freedom",
    r"upvote\s+(if|this)", r"comment\s+below\s+for",
]
SPAM_RE = re.compile("|".join(SPAM_KEYWORDS), re.IGNORECASE)

# ── Toxicity keyword lexicon (light-weight) ───────────────────────────────────
TOXIC_WORDS = {
    "idiot","moron","stupid","dumb","loser","pathetic","garbage","trash",
    "worthless","disgusting","horrible","awful","terrible","kill","die",
    "hate","disgusting","retard","shut up","go away","nobody cares",
}

# ── URL / mention patterns ─────────────────────────────────────────────────────
URL_RE      = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE  = re.compile(r"\bu/\w+")
SUB_RE      = re.compile(r"\br/\w+")


# ── Text cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Lowercase, strip URLs, punctuation, digits, and stopwords.
    Returns a clean token-joined string.
    """
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = SUB_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)  # keep only letters
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


# ── Simple TF-IDF (no sklearn needed for inference) ──────────────────────────
class SimpleTFIDF:
    """
    Lightweight TF-IDF that can be fitted on a corpus and
    serialised with pickle alongside the main model.
    """

    def __init__(self, max_features: int = 500):
        self.max_features = max_features
        self.vocab_: dict[str, int] = {}
        self.idf_: dict[str, float] = {}

    def fit(self, corpus: List[str]) -> "SimpleTFIDF":
        """Fit on list of cleaned text strings."""
        N = len(corpus)
        df: Counter = Counter()
        for doc in corpus:
            df.update(set(doc.split()))
        # Keep top features by document frequency
        top = [w for w, _ in df.most_common(self.max_features)]
        self.vocab_ = {w: i for i, w in enumerate(top)}
        self.idf_   = {
            w: math.log((N + 1) / (cnt + 1)) + 1
            for w, cnt in df.items() if w in self.vocab_
        }
        return self

    def transform(self, corpus: List[str]) -> List[List[float]]:
        V = len(self.vocab_)
        result = []
        for doc in corpus:
            tf_raw: Counter = Counter(doc.split())
            total = max(sum(tf_raw.values()), 1)
            vec = [0.0] * V
            for w, cnt in tf_raw.items():
                if w in self.vocab_:
                    tf  = cnt / total
                    idf = self.idf_.get(w, 1.0)
                    vec[self.vocab_[w]] = tf * idf
            result.append(vec)
        return result

    def fit_transform(self, corpus: List[str]) -> List[List[float]]:
        return self.fit(corpus).transform(corpus)

    def transform_one(self, text: str) -> List[float]:
        return self.transform([text])[0]


# ── NLP feature extraction ────────────────────────────────────────────────────
def extract_nlp_features(texts: List[str]) -> dict:
    """
    Given a list of post/comment strings, return a dict of NLP-derived
    scalar features (NOT the TF-IDF vector — those are handled separately).
    """
    if not texts:
        return _empty_nlp_features()

    combined = " ".join(texts)
    combined_lower = combined.lower()

    # ── Spam signals ──────────────────────────────────────────────────────────
    spam_hit_count  = len(SPAM_RE.findall(combined_lower))
    url_count       = len(URL_RE.findall(combined))
    url_density     = url_count / max(len(texts), 1)

    # ── Repetition ────────────────────────────────────────────────────────────
    cleaned_docs = [clean_text(t) for t in texts]
    all_words    = " ".join(cleaned_docs).split()
    vocab_size   = len(set(all_words))
    total_words  = max(len(all_words), 1)
    lexical_diversity = vocab_size / total_words

    # Inter-document similarity: if many posts share same phrases → repetitive
    if len(cleaned_docs) > 1:
        bigrams_per_doc = [set(zip(d.split(), d.split()[1:])) for d in cleaned_docs]
        shared = bigrams_per_doc[0]
        for bg in bigrams_per_doc[1:]:
            shared &= bg
        repetition_score = len(shared) / max(
            sum(len(b) for b in bigrams_per_doc) / len(bigrams_per_doc), 1
        )
    else:
        repetition_score = 0.0

    # ── Toxicity ──────────────────────────────────────────────────────────────
    words_in_text = set(combined_lower.split())
    toxic_word_count = len(words_in_text & TOXIC_WORDS)

    # ── Sentiment (rule-based VADER-lite) ─────────────────────────────────────
    pos_words = {"great","good","love","excellent","awesome","amazing","best",
                 "fantastic","wonderful","happy","positive","helpful","nice"}
    neg_words = {"bad","hate","terrible","awful","horrible","worst","disgusting",
                 "angry","negative","sad","poor","useless","wrong","problem"}
    pos_cnt = sum(1 for w in words_in_text if w in pos_words)
    neg_cnt = sum(1 for w in words_in_text if w in neg_words)
    sentiment_score = (pos_cnt - neg_cnt) / max(pos_cnt + neg_cnt, 1)

    # ── Structural signals ────────────────────────────────────────────────────
    avg_len          = sum(len(t) for t in texts) / len(texts)
    exclaim_density  = combined.count("!") / max(len(combined), 1)
    question_density = combined.count("?") / max(len(combined), 1)
    caps_ratio       = sum(1 for c in combined if c.isupper()) / max(len(combined), 1)

    return {
        "spam_hit_count":       spam_hit_count,
        "url_count":            url_count,
        "url_density":          round(url_density, 4),
        "lexical_diversity":    round(lexical_diversity, 4),
        "repetition_score":     round(repetition_score, 4),
        "toxic_word_count":     toxic_word_count,
        "sentiment_score":      round(sentiment_score, 4),
        "avg_text_length":      round(avg_len, 2),
        "exclaim_density":      round(exclaim_density, 6),
        "question_density":     round(question_density, 6),
        "caps_ratio":           round(caps_ratio, 4),
    }


def _empty_nlp_features() -> dict:
    return {
        "spam_hit_count":    0,
        "url_count":         0,
        "url_density":       0.0,
        "lexical_diversity": 0.0,
        "repetition_score":  0.0,
        "toxic_word_count":  0,
        "sentiment_score":   0.0,
        "avg_text_length":   0.0,
        "exclaim_density":   0.0,
        "question_density":  0.0,
        "caps_ratio":        0.0,
    }


def get_text_for_tfidf(texts: List[str]) -> str:
    """Clean and join all texts into a single string for TF-IDF."""
    return clean_text(" ".join(texts))


def explain_text_signals(texts: List[str]) -> List[str]:
    """
    Return human-readable strings describing suspicious text signals.
    Used in the explainability layer.
    """
    feats   = extract_nlp_features(texts)
    signals = []

    if feats["spam_hit_count"] >= 2:
        signals.append(f"Content contains {feats['spam_hit_count']} spam-like phrases")
    if feats["url_density"] > 1.5:
        signals.append(f"High link density ({feats['url_count']} URLs across posts)")
    if feats["lexical_diversity"] < 0.30:
        signals.append("Low vocabulary diversity — repetitive or templated text")
    if feats["repetition_score"] > 0.25:
        signals.append("Posts share many repeated phrases (copy-paste behaviour)")
    if feats["toxic_word_count"] >= 3:
        signals.append(f"Elevated toxicity: {feats['toxic_word_count']} toxic words detected")
    if feats["caps_ratio"] > 0.15:
        signals.append(f"Excessive CAPS usage ({feats['caps_ratio']*100:.0f}% of text)")
    if feats["sentiment_score"] < -0.5:
        signals.append("Strongly negative / hostile tone in posts")

    return signals
