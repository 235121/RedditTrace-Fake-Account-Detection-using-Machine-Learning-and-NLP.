"""
model/train.py
==============
Synthetic dataset generation + full ML pipeline training.

Pipeline
--------
1. Generate 2 000-row synthetic dataset (fake / real Reddit profiles)
2. Extract numerical + NLP scalar features
3. Fit TF-IDF on text corpus
4. Combine features
5. Train Logistic Regression, Random Forest, Gradient Boosting
6. Evaluate each with accuracy / precision / recall / F1 / confusion matrix
7. Select best model by F1
8. Save model.pkl + vectorizer.pkl + label_encoder.pkl + feature_meta.pkl

Run:
    cd project/
    python model/train.py
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import random
import math
import numpy as np
from datetime import datetime, timezone, timedelta
from collections import Counter

from utils.feature_extraction import extract_features
from utils.nlp_processing import (
    extract_nlp_features, SimpleTFIDF, clean_text
)

# sklearn
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing  import StandardScaler
from sklearn.pipeline       import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics        import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Output paths ──────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH    = os.path.join(MODEL_DIR, "model.pkl")
VEC_PATH      = os.path.join(MODEL_DIR, "vectorizer.pkl")
META_PATH     = os.path.join(MODEL_DIR, "feature_meta.pkl")
DATASET_PATH  = os.path.join(os.path.dirname(MODEL_DIR), "data", "dataset.csv")
os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)


# ════════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATA GENERATION
# ════════════════════════════════════════════════════════════════════════════════

_REAL_SUBS = [
    "AskReddit","worldnews","funny","gaming","pics","science","movies","music",
    "todayilearned","technology","sports","news","books","cooking","DIY",
    "personalfinance","learnprogramming","Python","datascience","MachineLearning",
    "photography","travel","fitness","EarthPorn","lifehacks","philosophy",
]
_SPAM_SUBS  = ["deals","freestuff","giveaways","beermoney","advertising","promotions"]

_REAL_TEXTS = [
    "That's a great point, I hadn't considered that angle before.",
    "Interesting perspective! The key issue here is the broader context.",
    "Thanks for sharing this. Really informative thread overall.",
    "I've been following this topic for a while — glad more people are discussing.",
    "Could you share more details about your approach to this problem?",
    "I agree with most of what you said, though timing matters a lot here.",
    "This is exactly what I was looking for. Really appreciate the effort.",
    "Well researched post, the data you cited is really compelling.",
    "Has anyone else noticed this pattern? Curious what the community thinks.",
    "The discussion here is really thoughtful. Reddit at its best honestly.",
    "I work in this field and can confirm — this is accurate information.",
    "Not sure I fully agree but you make some valid points worth considering.",
    "Just wanted to add that there's a similar phenomenon in machine learning.",
    "The chart in the linked article really drives the point home nicely.",
    "Thanks for the link! I'll read the full paper this weekend.",
    "This reminds me of a documentary I watched last year about the same topic.",
    "Question for the thread: how does this apply in international contexts?",
    "Solid analysis. Have you published anything on this topic formally?",
    "I came here to say exactly this. You've worded it better than I could.",
    "Bookmarked. This will be useful for my project next semester.",
]

_SPAM_TEXTS = [
    "Check my profile for amazing deals! Click here now!!!",
    "DM me for exclusive crypto signals — 100% profit guaranteed!!!",
    "Buy now! Limited time offer. Visit my site for free money!",
    "Earn $500 daily from home. No risk! Promo code inside! Click here!!!",
    "Follow me for more content! Check out my new post! Upvote if you agree!!!",
    "Investment opportunity! Passive income guaranteed! Click the link in bio!",
    "I made $3000 in one week working from home. DM me to learn how.",
    "Discount code: SAVE50. Visit my store. Buy now before offer expires!!!",
    "Join our community! Sign up today for exclusive access. Limited spots!!!",
    "Check this out! Free giveaway! Upvote this post! Share with everyone!!!",
]


def _make_fake_username(rng: random.Random) -> str:
    """Generate a bot-like username."""
    prefix = rng.choice(["user","bot","acc","tmp","acct","new","anon"])
    suffix = "".join([str(rng.randint(0,9)) for _ in range(rng.randint(4,8))])
    return prefix + suffix


def _make_real_username(rng: random.Random) -> str:
    """Generate a human-like username."""
    adj  = rng.choice(["Cool","Happy","Lazy","Brave","Quiet","Clever","Witty","Lucky"])
    noun = rng.choice(["Fox","Wolf","Eagle","Panda","Tiger","Hawk","Bear","Lynx"])
    num  = rng.choice(["", str(rng.randint(1,99))])
    return adj + noun + num


def _make_fake_profile(rng: random.Random) -> dict:
    age_days      = rng.randint(1, 120)
    link_karma    = rng.randint(0, 80)
    comment_karma = rng.randint(0, 200)
    post_cnt      = rng.randint(0, 8)
    comment_cnt   = rng.randint(0, 25)
    n_texts       = rng.randint(1, 12)
    texts         = rng.choices(_SPAM_TEXTS, k=n_texts)
    subs          = rng.choices(_SPAM_SUBS,  k=max(post_cnt+comment_cnt, 2))
    hours         = [rng.randint(0, 5) for _ in range(post_cnt + comment_cnt)]
    created_utc   = (datetime.now(timezone.utc) - timedelta(days=age_days)).timestamp()

    return {
        "username":        _make_fake_username(rng),
        "created_utc":     created_utc,
        "link_karma":      link_karma,
        "comment_karma":   comment_karma,
        "post_count":      post_cnt,
        "comment_count":   comment_cnt,
        "subreddits":      subs,
        "posts_text":      rng.choices(texts, k=max(post_cnt, 1)),
        "comments_text":   rng.choices(texts, k=max(comment_cnt, 1)),
        "verified_email":  rng.random() < 0.10,
        "is_mod":          False,
        "has_reddit_gold": False,
        "posting_hours":   hours,
    }


def _make_real_profile(rng: random.Random) -> dict:
    age_days      = rng.randint(200, 3000)
    link_karma    = rng.randint(200, 20000)
    comment_karma = rng.randint(500, 50000)
    post_cnt      = rng.randint(10, 300)
    comment_cnt   = rng.randint(50, 1500)
    n_texts       = rng.randint(5, 20)
    texts         = rng.choices(_REAL_TEXTS, k=n_texts)
    subs          = rng.choices(_REAL_SUBS,  k=rng.randint(5, 20))
    hours         = [rng.randint(6, 23) for _ in range(post_cnt + comment_cnt)]
    created_utc   = (datetime.now(timezone.utc) - timedelta(days=age_days)).timestamp()

    return {
        "username":        _make_real_username(rng),
        "created_utc":     created_utc,
        "link_karma":      link_karma,
        "comment_karma":   comment_karma,
        "post_count":      post_cnt,
        "comment_count":   comment_cnt,
        "subreddits":      subs,
        "posts_text":      rng.choices(texts, k=max(post_cnt, 1)),
        "comments_text":   rng.choices(texts, k=max(comment_cnt, 1)),
        "verified_email":  rng.random() > 0.15,
        "is_mod":          rng.random() > 0.85,
        "has_reddit_gold": rng.random() > 0.60,
        "posting_hours":   hours,
    }


def generate_dataset(n: int = 2000, seed: int = SEED) -> tuple[list, list, list]:
    """
    Returns (profiles, labels, texts) where
      profiles : list of raw user dicts
      labels   : list of int  (0=real, 1=fake)
      texts    : list of str  (cleaned combined text per profile)
    """
    rng      = random.Random(seed)
    profiles = []
    labels   = []
    texts    = []

    n_fake = n // 2
    n_real = n - n_fake

    for _ in range(n_fake):
        p = _make_fake_profile(rng)
        profiles.append(p)
        labels.append(1)
        texts.append(clean_text(" ".join(p["posts_text"] + p["comments_text"])))

    for _ in range(n_real):
        p = _make_real_profile(rng)
        profiles.append(p)
        labels.append(0)
        texts.append(clean_text(" ".join(p["posts_text"] + p["comments_text"])))

    # Shuffle
    combined = list(zip(profiles, labels, texts))
    rng.shuffle(combined)
    profiles, labels, texts = zip(*combined)
    return list(profiles), list(labels), list(texts)


# ════════════════════════════════════════════════════════════════════════════════
# 2.  FEATURE MATRIX BUILDER
# ════════════════════════════════════════════════════════════════════════════════

def build_feature_matrix(
    profiles: list,
    tfidf: SimpleTFIDF | None = None,
    fit_tfidf: bool = False,
) -> tuple[np.ndarray, list[str], SimpleTFIDF]:
    """
    Combine numerical + NLP scalar + TF-IDF features into a matrix.
    Returns (X, feature_names, tfidf).
    """
    num_rows    = []
    num_names   = None
    nlp_rows    = []
    nlp_names   = None
    text_corpus = []

    for p in profiles:
        all_text = p["posts_text"] + p["comments_text"]

        # Numerical features
        num_feats = extract_features(p)
        if num_names is None:
            num_names = list(num_feats.keys())
        num_rows.append(list(num_feats.values()))

        # NLP scalar features
        nlp_feats = extract_nlp_features(all_text)
        if nlp_names is None:
            nlp_names = list(nlp_feats.keys())
        nlp_rows.append(list(nlp_feats.values()))

        # Text for TF-IDF
        text_corpus.append(clean_text(" ".join(all_text)))

    num_arr = np.array(num_rows, dtype=float)
    nlp_arr = np.array(nlp_rows, dtype=float)

    # Fit or apply TF-IDF
    if tfidf is None:
        tfidf = SimpleTFIDF(max_features=200)
    if fit_tfidf:
        tfidf_arr = np.array(tfidf.fit_transform(text_corpus), dtype=float)
    else:
        tfidf_arr = np.array(tfidf.transform(text_corpus), dtype=float)

    tfidf_names = [f"tfidf_{w}" for w in tfidf.vocab_]

    X            = np.hstack([num_arr, nlp_arr, tfidf_arr])
    feature_names = num_names + nlp_names + tfidf_names

    return X, feature_names, tfidf


# ════════════════════════════════════════════════════════════════════════════════
# 3.  MODEL TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════════════════════════

def evaluate(name: str, clf, X_test, y_test) -> float:
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred, zero_division=0)
    rec    = recall_score(y_test, y_pred, zero_division=0)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"  Confusion Matrix:")
    print(f"                Pred Real  Pred Fake")
    print(f"  Actual Real   {cm[0][0]:8d}   {cm[0][1]:8d}")
    print(f"  Actual Fake   {cm[1][0]:8d}   {cm[1][1]:8d}")
    return f1


def train():
    print("\n" + "═"*60)
    print("  REDDIT FAKE PROFILE DETECTOR — TRAINING PIPELINE")
    print("═"*60)

    # ── Step 1: Data ────────────────────────────────────────────────────────
    print("\n[1/5] Generating synthetic dataset (2 000 profiles) …")
    profiles, labels, _ = generate_dataset(n=2000)
    y = np.array(labels)
    fake_cnt = int(y.sum())
    print(f"      Real: {len(y)-fake_cnt} | Fake: {fake_cnt} | Total: {len(y)}")

    # ── Step 2: Features ────────────────────────────────────────────────────
    print("\n[2/5] Building feature matrix …")
    X, feature_names, tfidf = build_feature_matrix(
        profiles, fit_tfidf=True
    )
    print(f"      Feature matrix: {X.shape[0]} rows × {X.shape[1]} columns")
    print(f"      Numerical: {len([n for n in feature_names if not n.startswith('tfidf')])} | TF-IDF: {len(tfidf.vocab_)}")

    # Replace NaN / Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Step 3: Split ───────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"\n[3/5] Split → Train: {len(y_train)} | Test: {len(y_test)}")

    # ── Step 4: Train candidates ────────────────────────────────────────────
    print("\n[4/5] Training models …")

    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000, C=1.0, class_weight="balanced",
                solver="lbfgs", random_state=SEED
            )),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=None,
                min_samples_split=4, class_weight="balanced",
                n_jobs=-1, random_state=SEED
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.08,
                max_depth=5, subsample=0.8,
                random_state=SEED
            )),
        ]),
    }

    results: dict[str, float] = {}
    fitted:  dict[str, object]= {}

    for name, pipe in candidates.items():
        print(f"\n  Fitting {name} …")
        pipe.fit(X_train, y_train)
        f1 = evaluate(name, pipe, X_test, y_test)
        results[name] = f1
        fitted[name]  = pipe

    # ── Step 5: Select best ─────────────────────────────────────────────────
    best_name = max(results, key=results.get)
    best_model= fitted[best_name]
    best_f1   = results[best_name]

    print(f"\n[5/5] Best model → {best_name}  (F1 = {best_f1*100:.2f}%)")

    # Feature importance (RF or GB only)
    if best_name in ("Random Forest", "Gradient Boosting"):
        estimator = best_model.named_steps["clf"]
        fi = estimator.feature_importances_
        top_idx = np.argsort(fi)[::-1][:15]
        print("\n  Top-15 Feature Importances:")
        for i in top_idx:
            bar = "█" * int(fi[i] * 60)
            print(f"  {feature_names[i]:<35s} {bar} {fi[i]:.4f}")

    # ── Save artefacts ──────────────────────────────────────────────────────
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    with open(VEC_PATH, "wb") as f:
        pickle.dump(tfidf, f)

    meta = {
        "feature_names": feature_names,
        "model_name":    best_name,
        "best_f1":       best_f1,
        "n_num_features": len([n for n in feature_names if not n.startswith("tfidf")]),
    }
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)

    # Save CSV dataset
    import csv
    _save_csv(profiles, labels, feature_names, X)

    print(f"\n  ✓ model.pkl      → {MODEL_PATH}")
    print(f"  ✓ vectorizer.pkl → {VEC_PATH}")
    print(f"  ✓ feature_meta.pkl → {META_PATH}")
    print(f"  ✓ dataset.csv    → {DATASET_PATH}")
    print("\nTraining complete ✓\n")

    return best_model, tfidf, meta


def _save_csv(profiles, labels, feature_names, X):
    import csv
    num_nlp_features = len([n for n in feature_names if not n.startswith("tfidf")])
    col_names = ["username", "label"] + feature_names[:num_nlp_features]
    with open(DATASET_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(col_names)
        for i, (p, lbl) in enumerate(zip(profiles, labels)):
            row = [p["username"], lbl] + list(X[i, :num_nlp_features])
            writer.writerow(row)


if __name__ == "__main__":
    train()
