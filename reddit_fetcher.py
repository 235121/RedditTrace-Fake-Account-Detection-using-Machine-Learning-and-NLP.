"""
utils/reddit_fetcher.py
========================
Fetches a Reddit user's profile data using PRAW.
Falls back to a synthetic profile when credentials are not set or
the user is not found.

Configure real credentials via environment variables:
    REDDIT_CLIENT_ID
    REDDIT_CLIENT_SECRET
    REDDIT_USER_AGENT
"""

from __future__ import annotations
import os
import random
import math
from datetime import datetime, timezone, timedelta
from typing import Any

# Optional PRAW import
try:
    import praw
    PRAW_AVAILABLE = True
except ImportError:
    PRAW_AVAILABLE = False


# ── Reddit API client ──────────────────────────────────────────────────────────
def _get_reddit_client():
    client_id     = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent    = os.getenv("REDDIT_USER_AGENT", "FakeDetector/1.0")
    if not (client_id and client_secret):
        return None
    if not PRAW_AVAILABLE:
        return None
    try:
        return praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
    except Exception:
        return None


# ── Live fetch ─────────────────────────────────────────────────────────────────
def fetch_user_data(username: str) -> dict[str, Any]:
    """
    Try to fetch real Reddit data; fall back to a deterministic synthetic
    profile so the system always returns a result.
    """
    reddit = _get_reddit_client()
    if reddit:
        try:
            return _fetch_live(reddit, username)
        except Exception as exc:
            print(f"[PRAW] Error for u/{username}: {exc}")

    # Fallback: generate synthetic profile seeded by username hash
    return _synthetic_profile(username)


def _fetch_live(reddit, username: str) -> dict[str, Any]:
    """Extract profile data from a live PRAW Redditor object."""
    redditor = reddit.redditor(username)
    _ = redditor.id  # trigger fetch; raises NotFound if user doesn't exist

    posts_text    = []
    comments_text = []
    subreddits    = []
    posting_hours = []

    # Recent submissions
    try:
        for sub in redditor.submissions.new(limit=50):
            posts_text.append(f"{sub.title} {sub.selftext or ''}")
            subreddits.append(str(sub.subreddit))
            posting_hours.append(
                datetime.fromtimestamp(sub.created_utc, tz=timezone.utc).hour
            )
    except Exception:
        pass

    # Recent comments
    try:
        for c in redditor.comments.new(limit=50):
            comments_text.append(c.body)
            subreddits.append(str(c.subreddit))
            posting_hours.append(
                datetime.fromtimestamp(c.created_utc, tz=timezone.utc).hour
            )
    except Exception:
        pass

    return {
        "username":       username,
        "created_utc":    redditor.created_utc,
        "link_karma":     redditor.link_karma,
        "comment_karma":  redditor.comment_karma,
        "post_count":     len(posts_text),
        "comment_count":  len(comments_text),
        "subreddits":     subreddits,
        "posts_text":     posts_text,
        "comments_text":  comments_text,
        "verified_email": getattr(redditor, "has_verified_email", False),
        "is_mod":         getattr(redditor, "is_mod", False),
        "has_reddit_gold":getattr(redditor, "is_gold", False),
        "posting_hours":  posting_hours,
        "source":         "live",
    }


# ── Synthetic profile generator ───────────────────────────────────────────────
# Deterministic so the same username always produces the same result.

_REAL_SUBS = [
    "AskReddit","worldnews","funny","gaming","pics","science","movies","music",
    "todayilearned","technology","sports","news","books","cooking","DIY",
    "personalfinance","learnprogramming","Python","datascience","MachineLearning",
]
_SPAM_SUBS = [
    "deals","freestuff","giveaways","beermoney","advertising","promotions",
]

_REAL_COMMENTS = [
    "That's a great point, I hadn't considered that angle before.",
    "Interesting perspective! I think the key issue here is the context.",
    "Thanks for sharing this. Really informative thread.",
    "I've been following this topic for a while - glad to see more discussion.",
    "Could you share more details about how you approached this problem?",
    "I agree with most of what you said, though I'd add that timing matters.",
    "This is exactly what I was looking for. Bookmarked!",
    "The comments here are gold. Reddit at its best.",
    "Well researched post, appreciate the effort you put in.",
    "Has anyone else noticed this pattern? Curious what others think.",
]
_SPAM_COMMENTS = [
    "Check my profile for amazing deals! Click here now!!!",
    "DM me for exclusive crypto signals — 100% profit guaranteed!!!",
    "Buy now! Limited time offer. Visit my site for free money!",
    "Earn $500 daily from home. No risk. Promo code inside. Click here!!!",
    "Follow me for more content! Check out my new post! Upvote if you agree!!!",
    "Investment opportunity! Passive income guaranteed! Click link in bio!",
]

def _synthetic_profile(username: str) -> dict[str, Any]:
    """
    Generate a plausible synthetic profile seeded by the username hash
    so results are deterministic and reproducible.
    """
    rng = random.Random(hash(username) % (2**32))

    # Classify by name entropy as a rough heuristic
    is_suspicious = _looks_fake_name(username, rng)

    if is_suspicious:
        age_days       = rng.randint(1, 90)
        link_karma     = rng.randint(0, 50)
        comment_karma  = rng.randint(0, 100)
        post_count     = rng.randint(0, 5)
        comment_count  = rng.randint(0, 20)
        subs           = rng.choices(_SPAM_SUBS, k=rng.randint(2, 8))
        posts_text     = rng.choices(_SPAM_COMMENTS, k=rng.randint(0, 3))
        comments_text  = rng.choices(_SPAM_COMMENTS, k=rng.randint(2, 10))
        hours          = [rng.randint(0, 3) for _ in range(post_count + comment_count)]
    else:
        age_days       = rng.randint(180, 2500)
        link_karma     = rng.randint(100, 15000)
        comment_karma  = rng.randint(500, 30000)
        post_count     = rng.randint(10, 200)
        comment_count  = rng.randint(50, 1000)
        subs           = rng.choices(_REAL_SUBS, k=rng.randint(5, 20))
        posts_text     = rng.choices(_REAL_COMMENTS, k=rng.randint(5, 15))
        comments_text  = rng.choices(_REAL_COMMENTS, k=rng.randint(10, 30))
        hours          = [rng.randint(6, 23) for _ in range(post_count + comment_count)]

    created_utc = (
        datetime.now(timezone.utc) - timedelta(days=age_days)
    ).timestamp()

    return {
        "username":        username,
        "created_utc":     created_utc,
        "link_karma":      link_karma,
        "comment_karma":   comment_karma,
        "post_count":      post_count,
        "comment_count":   comment_count,
        "subreddits":      subs,
        "posts_text":      posts_text,
        "comments_text":   comments_text,
        "verified_email":  not is_suspicious and rng.random() > 0.3,
        "is_mod":          not is_suspicious and rng.random() > 0.9,
        "has_reddit_gold": not is_suspicious and rng.random() > 0.7,
        "posting_hours":   hours,
        "source":          "synthetic",
    }


def _looks_fake_name(username: str, rng: random.Random) -> bool:
    """Heuristic: high digit ratio or very short names lean suspicious."""
    digits     = sum(c.isdigit() for c in username)
    digit_ratio = digits / max(len(username), 1)
    if digit_ratio > 0.5:
        return True
    if len(username) <= 5 and digits > 0:
        return True
    if len(username) >= 18 and digits >= 4:
        return True
    return rng.random() < 0.25   # 25% chance of being fake for random names
