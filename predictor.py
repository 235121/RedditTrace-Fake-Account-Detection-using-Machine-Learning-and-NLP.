"""
utils/predictor.py
==================
Loads trained artefacts and exposes a single predict() function
that returns a structured result with full explainability.
"""

from __future__ import annotations
import os
import pickle
import numpy as np
from typing import Any

from utils.feature_extraction import extract_features
from utils.nlp_processing     import (
    extract_nlp_features, clean_text, explain_text_signals
)
from utils.reddit_fetcher     import fetch_user_data

# ── Artefact paths ─────────────────────────────────────────────────────────────
_BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(_BASE, "model", "model.pkl")
VEC_PATH   = os.path.join(_BASE, "model", "vectorizer.pkl")
META_PATH  = os.path.join(_BASE, "model", "feature_meta.pkl")


def _load():
    """Load artefacts once (cached in module scope)."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VEC_PATH, "rb") as f:
        tfidf = pickle.load(f)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    return model, tfidf, meta


_model, _tfidf, _meta = _load()


# ── Public API ─────────────────────────────────────────────────────────────────
def predict(username: str) -> dict[str, Any]:
    """
    Full prediction pipeline:
      1. Fetch user data (live Reddit API or synthetic fallback)
      2. Extract numerical + NLP scalar features
      3. Apply TF-IDF on text
      4. Run model
      5. Explain result

    Returns
    -------
    {
        "username"         : str,
        "verdict"          : "Fake" | "Genuine",
        "confidence"       : float (0-100),
        "probability"      : {"genuine": float, "fake": float},
        "risk_level"       : "High" | "Medium" | "Low",
        "reasons"          : list[str],
        "feature_scores"   : dict[str, float],   # top important features
        "nlp_signals"      : list[str],
        "profile_summary"  : dict,
        "data_source"      : "live" | "synthetic",
    }
    """
    # 1. Fetch
    user_data  = fetch_user_data(username)
    all_text   = user_data.get("posts_text", []) + user_data.get("comments_text", [])

    # 2. Numerical features
    num_feats  = extract_features(user_data)
    nlp_feats  = extract_nlp_features(all_text)

    # 3. TF-IDF
    clean      = clean_text(" ".join(all_text))
    tfidf_vec  = _tfidf.transform_one(clean)

    # 4. Assemble feature vector
    X = np.array(
        list(num_feats.values()) + list(nlp_feats.values()) + tfidf_vec,
        dtype=float,
    ).reshape(1, -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 5. Predict
    pred_class = int(_model.predict(X)[0])           # 0 = genuine, 1 = fake
    pred_proba = _model.predict_proba(X)[0]           # [p_genuine, p_fake]
    fake_prob  = round(float(pred_proba[1]) * 100, 1)
    real_prob  = round(float(pred_proba[0]) * 100, 1)
    verdict    = "Fake" if pred_class == 1 else "Genuine"
    confidence = fake_prob if pred_class == 1 else real_prob

    # Risk level
    if fake_prob >= 75:
        risk = "High"
    elif fake_prob >= 45:
        risk = "Medium"
    else:
        risk = "Low"

    # 6. Explainability
    feature_names = _meta["feature_names"]
    reasons       = _generate_reasons(num_feats, nlp_feats, user_data, verdict)
    nlp_signals   = explain_text_signals(all_text)

    # Feature importance (works for RF, GB; fallback for LR)
    top_feats = _top_feature_scores(X, feature_names, num_feats, nlp_feats)

    # Profile summary card
    age_days = num_feats["account_age_days"]
    summary  = {
        "account_age_days":  int(age_days),
        "total_karma":       int(num_feats["total_karma"]),
        "post_count":        int(user_data.get("post_count", 0)),
        "comment_count":     int(user_data.get("comment_count", 0)),
        "unique_subreddits": int(num_feats["unique_subreddits"]),
        "verified_email":    bool(user_data.get("verified_email", False)),
        "is_mod":            bool(user_data.get("is_mod", False)),
        "has_reddit_gold":   bool(user_data.get("has_reddit_gold", False)),
        "karma_per_day":     round(num_feats["karma_per_day"], 2),
        "posts_per_day":     round(num_feats["posts_per_day"], 3),
    }

    return {
        "username":        username,
        "verdict":         verdict,
        "confidence":      confidence,
        "probability":     {"genuine": real_prob, "fake": fake_prob},
        "risk_level":      risk,
        "reasons":         reasons,
        "feature_scores":  top_feats,
        "nlp_signals":     nlp_signals,
        "profile_summary": summary,
        "data_source":     user_data.get("source", "synthetic"),
    }


# ── Reason generation ──────────────────────────────────────────────────────────
def _generate_reasons(
    num_feats: dict, nlp_feats: dict, user_data: dict, verdict: str
) -> list[str]:
    reasons: list[str] = []
    ff_ratio   = num_feats["account_age_days"]
    age        = num_feats["account_age_days"]
    karma      = num_feats["total_karma"]
    posts_pd   = num_feats["posts_per_day"]
    night      = num_feats["night_posting_ratio"]
    hr_std     = num_feats["hour_std"]
    subs       = int(num_feats["unique_subreddits"])
    spam_hits  = int(nlp_feats["spam_hit_count"])
    lex_div    = nlp_feats["lexical_diversity"]
    url_den    = nlp_feats["url_density"]
    post_cnt   = user_data.get("post_count", 0)
    verified   = user_data.get("verified_email", False)

    if verdict == "Fake":
        if age < 60:
            reasons.append(f"Very new account — only {int(age)} days old")
        if karma < 100:
            reasons.append(f"Suspiciously low total karma ({int(karma)})")
        if posts_pd > 20:
            reasons.append(f"Unusually high posting frequency ({posts_pd:.1f} posts/day)")
        if night > 0.6:
            reasons.append(f"High night-time posting ratio ({night*100:.0f}%) — bot-like schedule")
        if hr_std < 2.0 and post_cnt > 5:
            reasons.append("Posts clustered in a very narrow time window (automated pattern)")
        if subs <= 2:
            reasons.append(f"Low subreddit diversity (only {subs} unique communities)")
        if spam_hits >= 2:
            reasons.append(f"Content contains {spam_hits} spam-related phrases")
        if lex_div < 0.20:
            reasons.append("Very low vocabulary diversity — likely templated content")
        if url_den > 2.0:
            reasons.append(f"Unusually high link density ({url_den:.1f} URLs per post)")
        if not verified:
            reasons.append("Email address not verified")
        if num_feats["username_random_score"] > 0.5:
            reasons.append("Username appears auto-generated (high digit/consonant ratio)")
        if not reasons:
            reasons.append("Combination of behavioural signals matches known fake-account patterns")
    else:
        if age > 365:
            reasons.append(f"Established account — {int(age)} days old")
        if karma > 1000:
            reasons.append(f"Healthy karma score ({int(karma):,})")
        if 0.1 < posts_pd < 15:
            reasons.append(f"Natural posting frequency ({posts_pd:.2f} posts/day)")
        if hr_std > 5:
            reasons.append(f"Diverse posting schedule (std {hr_std:.1f}h) — human pattern")
        if subs >= 5:
            reasons.append(f"Active in {subs} diverse subreddits")
        if verified:
            reasons.append("Email address verified")
        if lex_div > 0.4:
            reasons.append("Rich vocabulary diversity — authentic writing style")
        if spam_hits == 0:
            reasons.append("No spam keywords detected in content")
        if not reasons:
            reasons.append("Overall behavioural and textual profile is consistent with genuine users")

    return reasons[:6]   # cap at 6 for UI clarity


# ── Feature importance ─────────────────────────────────────────────────────────
def _top_feature_scores(
    X: np.ndarray,
    feature_names: list[str],
    num_feats: dict,
    nlp_feats: dict,
    top_k: int = 12,
) -> list[dict]:
    """
    Return the top-k most important feature values for display.
    Uses model feature_importances_ when available, else
    falls back to curated display of key features.
    """
    try:
        estimator = _model.named_steps.get("clf", _model)
        if hasattr(estimator, "feature_importances_"):
            fi     = estimator.feature_importances_
            top_idx= np.argsort(fi)[::-1][:top_k]
            return [
                {
                    "name":  feature_names[i].replace("_", " ").replace("tfidf ", "word: "),
                    "score": round(float(fi[i]) * 100, 2),
                    "value": round(float(X[0, i]), 4),
                }
                for i in top_idx if not feature_names[i].startswith("tfidf_")
            ][:top_k]
    except Exception:
        pass

    # Fallback: display curated key features
    display = {**num_feats, **nlp_feats}
    prioritised = [
        "account_age_days","total_karma","karma_per_day","posts_per_day",
        "comment_post_ratio","unique_subreddits","night_posting_ratio",
        "spam_hit_count","lexical_diversity","url_density",
        "username_random_score","hour_std",
    ]
    return [
        {
            "name":  k.replace("_", " "),
            "score": None,
            "value": round(float(display.get(k, 0)), 4),
        }
        for k in prioritised if k in display
    ][:top_k]
