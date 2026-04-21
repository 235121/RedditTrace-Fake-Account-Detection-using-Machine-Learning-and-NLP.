"""
utils/feature_extraction.py
============================
Extracts structured numerical / behavioural features from a Reddit
user profile dict.  Works with both live PRAW data and the synthetic
dataset used for training.
"""

from __future__ import annotations
import re
import math
from datetime import datetime, timezone
from typing import Any


# ── Constants ──────────────────────────────────────────────────────────────────
SUSPICIOUS_SUBREDDITS = {
    "spam", "marketing", "advertising", "promotions", "deals",
    "freestuff", "giveaways", "beermoney", "slavelabour",
}
SPAM_PATTERN = re.compile(
    r"(buy now|click here|limited offer|free money|earn \$|"
    r"discount code|promo code|check my profile|dm me|follow me|"
    r"visit my|check out my|check this out|make money|work from home)",
    re.IGNORECASE,
)


# ── Helper ─────────────────────────────────────────────────────────────────────
def _account_age_days(created_utc: float) -> float:
    """Return account age in days from a UNIX timestamp."""
    created = datetime.fromtimestamp(created_utc, tz=timezone.utc)
    now = datetime.now(tz=timezone.utc)
    return max((now - created).days, 1)   # avoid division by zero


# ── Main extractor ─────────────────────────────────────────────────────────────
def extract_features(user_data: dict[str, Any]) -> dict[str, float]:
    """
    Convert a raw user profile dict into a flat feature dict.

    Expected keys in user_data
    --------------------------
    username          : str
    created_utc       : float  (UNIX timestamp)
    link_karma        : int
    comment_karma     : int
    post_count        : int
    comment_count     : int
    subreddits        : list[str]   subreddits the user posted/commented in
    posts_text        : list[str]   recent post titles + bodies
    comments_text     : list[str]   recent comment bodies
    verified_email    : bool
    is_mod            : bool
    has_reddit_gold   : bool
    posting_hours     : list[int]   hour-of-day for each activity (0-23)
    """

    age_days       = _account_age_days(user_data.get("created_utc", datetime.now(timezone.utc).timestamp()))
    link_karma     = int(user_data.get("link_karma", 0))
    comment_karma  = int(user_data.get("comment_karma", 0))
    post_count     = int(user_data.get("post_count", 0))
    comment_count  = int(user_data.get("comment_count", 0))
    total_karma    = link_karma + comment_karma
    subreddits     = user_data.get("subreddits", [])
    posts_text     = user_data.get("posts_text", [])
    comments_text  = user_data.get("comments_text", [])
    posting_hours  = user_data.get("posting_hours", [])
    all_text       = posts_text + comments_text

    # ── Derived rates ──────────────────────────────────────────────────────────
    karma_per_day   = total_karma   / age_days
    posts_per_day   = post_count    / age_days
    comments_per_day= comment_count / age_days
    total_activity  = post_count + comment_count
    comment_post_ratio = (comment_count / post_count) if post_count > 0 else comment_count

    # ── Karma ratio (fake accounts often have skewed karma) ────────────────────
    link_comment_karma_ratio = (
        link_karma / (comment_karma + 1)
    )

    # ── Subreddit diversity ────────────────────────────────────────────────────
    unique_subs        = len(set(subreddits))
    suspicious_sub_cnt = sum(1 for s in subreddits if s.lower() in SUSPICIOUS_SUBREDDITS)
    subreddit_diversity = unique_subs / max(total_activity, 1)

    # ── NLP quick-features on raw text ────────────────────────────────────────
    combined = " ".join(all_text).lower()
    url_count   = len(re.findall(r"https?://\S+", combined))
    spam_hits   = len(SPAM_PATTERN.findall(combined))
    avg_text_len = (
        sum(len(t) for t in all_text) / len(all_text) if all_text else 0
    )

    # Repetition: ratio of unique words to total words
    words = combined.split()
    lexical_diversity = len(set(words)) / max(len(words), 1)

    # Exclamation / question mark density (clickbait signal)
    exclaim_density = combined.count("!") / max(len(combined), 1)

    # ── Temporal behaviour ─────────────────────────────────────────────────────
    # Bots often post in tight time clusters; high std dev = more human
    if len(posting_hours) > 1:
        mean_h = sum(posting_hours) / len(posting_hours)
        hour_std = math.sqrt(
            sum((h - mean_h) ** 2 for h in posting_hours) / len(posting_hours)
        )
    else:
        hour_std = 0.0

    # Night-time posting ratio (00:00–05:59)
    night_posts = sum(1 for h in posting_hours if h < 6)
    night_ratio = night_posts / max(len(posting_hours), 1)

    # ── Account trust signals ──────────────────────────────────────────────────
    verified_email   = int(user_data.get("verified_email", False))
    is_mod           = int(user_data.get("is_mod", False))
    has_reddit_gold  = int(user_data.get("has_reddit_gold", False))

    # Username features
    username = user_data.get("username", "")
    username_length  = len(username)
    username_has_nums = int(bool(re.search(r"\d", username)))
    username_random_score = _username_randomness(username)

    return {
        # ── Metadata ────────────────────────────────────────────────────────
        "account_age_days":           round(age_days, 2),
        "link_karma":                 link_karma,
        "comment_karma":              comment_karma,
        "total_karma":                total_karma,
        "post_count":                 post_count,
        "comment_count":              comment_count,
        # ── Derived rates ───────────────────────────────────────────────────
        "karma_per_day":              round(karma_per_day, 4),
        "posts_per_day":              round(posts_per_day, 4),
        "comments_per_day":           round(comments_per_day, 4),
        "comment_post_ratio":         round(comment_post_ratio, 4),
        "link_comment_karma_ratio":   round(link_comment_karma_ratio, 4),
        # ── Subreddit ───────────────────────────────────────────────────────
        "unique_subreddits":          unique_subs,
        "suspicious_subreddit_count": suspicious_sub_cnt,
        "subreddit_diversity":        round(subreddit_diversity, 4),
        # ── Text / NLP quick ────────────────────────────────────────────────
        "url_count":                  url_count,
        "spam_keyword_hits":          spam_hits,
        "avg_text_length":            round(avg_text_len, 2),
        "lexical_diversity":          round(lexical_diversity, 4),
        "exclaim_density":            round(exclaim_density, 6),
        # ── Temporal ────────────────────────────────────────────────────────
        "hour_std":                   round(hour_std, 4),
        "night_posting_ratio":        round(night_ratio, 4),
        # ── Trust ───────────────────────────────────────────────────────────
        "verified_email":             verified_email,
        "is_mod":                     is_mod,
        "has_reddit_gold":            has_reddit_gold,
        # ── Username ────────────────────────────────────────────────────────
        "username_length":            username_length,
        "username_has_numbers":       username_has_nums,
        "username_random_score":      round(username_random_score, 4),
    }


def _username_randomness(username: str) -> float:
    """
    Estimate how 'random' a username looks.
    Consecutive consonants + digit runs = higher score (more bot-like).
    Returns a value in [0, 1].
    """
    if not username:
        return 0.0
    # Ratio of digits
    digit_ratio = sum(c.isdigit() for c in username) / len(username)
    # Consecutive consonant run length
    consonants = set("bcdfghjklmnpqrstvwxyz")
    max_run = run = 0
    for ch in username.lower():
        if ch in consonants:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    consec_score = min(max_run / 6, 1.0)
    return (digit_ratio + consec_score) / 2


def get_feature_names() -> list[str]:
    """Return the ordered list of feature names (must match training order)."""
    dummy = {
        "created_utc": datetime.now(timezone.utc).timestamp(),
        "username": "test",
    }
    return list(extract_features(dummy).keys())
