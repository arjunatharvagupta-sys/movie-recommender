"""

- Ratings: 0..10 (0 saved), m -> 8, n -> no-watch
- Persists all preferences (including 0/not-seen)
- Filters: non-adult, English-only, non-animated
- Treats genres/keywords as comma-separated tokens (commas -> spaces)
- Any movie without a valid date is assigned release_year = 2025
- Adaptive survey starts with most-popular unasked movie
- Recommendations shown directly, scored by recency+popularity+similarity
"""

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors



# -----------------------
# CONFIG (edit these)
# -----------------------
csv_path = "TMDB_movie_dataset_v11.csv"           # path to your CSV
tfidf_max_features = 5000
nn_neighbors = 50
survey_iterations = 12
min_rated_for_manual = 15        # number of numeric ratings required to enable generate recs
user_ratings_file = "user_ratings.json"

# final scoring weights (recency dominant)
WEIGHT_RECENCY = 0.70
WEIGHT_POPULARITY = 0.20
WEIGHT_SIMILARITY = 0.10

# mapping for 'm' (maybe-like) to rating out of 10
MAYBE_LIKE_SCORE = 8

# -----------------------
# USER DATA HANDLING
# -----------------------
def load_user_ratings():
    """Load saved preferences (keep all entries including 'not_seen' zeros)."""
    if os.path.exists(user_ratings_file):
        with open(user_ratings_file, "r") as f:
            try:
                return json.load(f)
            except Exception:
                return {}
    return {}

def save_user_ratings(d):
    with open(user_ratings_file, "w") as f:
        json.dump(d, f, indent=2)

def now_ts():
    return datetime.now().isoformat() + "Z"

user_ratings = load_user_ratings()

# -----------------------
# LOAD & PREPROCESS MOVIES
# -----------------------
print("Loading movie data ...")
use_cols = [
    "title", "vote_average", "vote_count", "status", "release_date",
    "revenue", "runtime", "adult", "original_language", "genres", "keywords"
]
df = pd.read_csv(csv_path, usecols=use_cols, low_memory=False)

# Drop rows with missing titles
df = df[df["title"].notna()]

# Fill other missing values (leave release_date as-is for parsing)
df.fillna({
    "status": "Unknown",
    "release_date": "2025-01-01",
    "genres": "",
    "keywords": "",
    "original_language": "Unknown",
    "vote_average": 0,
    "vote_count": 0,
    "revenue": 0,
    "runtime": 0,
    "adult": 0
}, inplace=True)

# Remove adult movies
df = df[df["adult"] == 0].reset_index(drop=True)

# Keep only English movies
df = df[df["original_language"].astype(str).str.lower() == "en"].reset_index(drop=True)

# Use comma separators: convert comma lists to space-separated tokens for TF-IDF
# e.g. "Action, Adventure, Sci-Fi" -> "Action Adventure Sci-Fi"
df["genres"] = df["genres"].astype(str).fillna("").str.replace(r"\s*,\s*", " ", regex=True).str.strip()
df["keywords"] = df["keywords"].astype(str).fillna("").str.replace(r"\s*,\s*", " ", regex=True).str.strip()

# Remove animated movies (look for 'animation' in genres OR 'animated' in keywords)
df = df[
    (~df["genres"].str.contains("animation", case=False, na=False)) &
    (~df["keywords"].str.contains("animated", case=False, na=False))
].reset_index(drop=True)

# Parse release_date; undated -> year 2025
parsed_dates = pd.to_datetime(df["release_date"], errors="coerce")
df["release_year"] = parsed_dates.dt.year
df["release_year"] = df["release_year"].fillna(2025).astype(int)

# Build tags for TF-IDF (genres + keywords + language + status)
# Since we converted commas to spaces, tokens will be separated correctly.
df["tags"] = (
    df["genres"].astype(str) + " " +
    df["keywords"].astype(str) + " " +
    df["original_language"].astype(str) + " " +
    df["status"].astype(str)
)

# Numeric features used in vector
numeric_features = ["vote_average", "vote_count", "runtime", "revenue", "release_year"]
scaler = StandardScaler()
numeric_matrix = scaler.fit_transform(df[numeric_features])

# TF-IDF for text features (works nicely with comma -> space tokenization)
vectorizer = TfidfVectorizer(max_features=tfidf_max_features, stop_words="english")
text_matrix = vectorizer.fit_transform(df["tags"].astype(str))

# Combine numeric + text into sparse feature matrix
numeric_sparse = csr_matrix(numeric_matrix)
features = hstack([numeric_sparse, text_matrix], format="csr")

# title -> indices map (lowercased) for manual search
title_to_idx = {}
for idx, t in enumerate(df["title"].astype(str)):
    title_to_idx.setdefault(t.strip().lower(), []).append(idx)

# Fit NearestNeighbors on features
nn = NearestNeighbors(n_neighbors=nn_neighbors, metric="cosine", n_jobs=-1)
nn.fit(features)

# -----------------------
# UTILS: Recording / profile
# -----------------------
def record_preference(idx, preference, rating_value):
    """
    preference: 'rating' | 'maybe_like' | 'no_watch' | 'not_seen'
    rating_value: int 0..10
    Persist everything (including not_seen zeros) so app remembers seen/unseen.
    """
    title = df.at[idx, "title"]
    movie_id = str(idx)
    rec = {
        "title": title,
        "movie_idx": int(idx),
        "preference": preference,
        "rating": int(rating_value),
        "watched": True if (preference == "rating" and rating_value > 0) else False,
        "ts": now_ts()
    }
    user_ratings[movie_id] = rec
    save_user_ratings(user_ratings)

def get_unasked_indices():
    """
    Indices not present in persistent user_ratings (we persist 0s), so saved 'not_seen' will be excluded from unasked.
    """
    asked_idxs = set(v["movie_idx"] for v in user_ratings.values())
    all_idxs = set(range(len(df)))
    return np.array(list(all_idxs - asked_idxs), dtype=int)

def build_user_profile():
    """
    Weighted average of positively signaled items:
      - explicit numeric ratings > 0 (preference == 'rating')
      - maybe_like entries (preference == 'maybe_like', rating stored as MAYBE_LIKE_SCORE)
    Weight each item by (rating * max(1, vote_count)) to include popularity.
    """
    positive_entries = []
    for v in user_ratings.values():
        if v.get("preference") == "rating" and v.get("rating", 0) > 0:
            positive_entries.append(v)
        elif v.get("preference") == "maybe_like":
            positive_entries.append(v)
    if not positive_entries:
        return None

    idxs = [e["movie_idx"] for e in positive_entries]
    weights = np.array([e["rating"] * max(1, df.at[e["movie_idx"], "vote_count"]) for e in positive_entries], dtype=float)
    total = weights.sum()
    if total <= 0:
        weights = np.ones_like(weights)
        total = weights.sum()
    weights /= total

    sub = features[idxs]
    profile = weights @ sub
    return csr_matrix(profile.reshape(1, -1))

# -----------------------
# INPUT / SURVEY LOGIC (0..10 + m/n)
# -----------------------
def ask_rating_for_index(idx):
    title = df.at[idx, "title"]
    print(f"\nMovie: {title}")
    print("Options:")
    print("  1-10 -> you have seen it; give a rating (10 best)")
    print("  0    -> you have NOT seen it (this will be saved so app knows you've been asked)")
    print("  m    -> I think I would like it (implicit positive, not watched; stored as 8/10)")
    print("  n    -> I don't want to watch it (exclude from recommendations)")
    while True:
        resp = input("Your choice (1-10, 0, m, n): ").strip().lower()
        if resp == "m":
            record_preference(idx, preference="maybe_like", rating_value=MAYBE_LIKE_SCORE)
            print(f"Saved preference: maybe-like ({MAYBE_LIKE_SCORE}/10) for '{title}'")
            return "maybe_like"
        if resp == "n":
            record_preference(idx, preference="no_watch", rating_value=0)
            print(f"Saved preference: do-not-watch for '{title}'")
            return "no_watch"
        if resp.isdigit():
            r = int(resp)
            if 0 <= r <= 10:
                if r == 0:
                    record_preference(idx, preference="not_seen", rating_value=0)
                    print(f"Marked as not seen and saved: '{title}'")
                    return "not_seen"
                else:
                    record_preference(idx, preference="rating", rating_value=r)
                    print(f"Saved rating: {r}/10 for '{title}'")
                    return "rating"
        print("Invalid input — use 1-10, 0, m, or n.")

def get_best_unasked_candidate_by_profile(profile_vec, excluded=set()):
    unasked = get_unasked_indices()
    mask = np.array([i not in excluded for i in unasked])
    candidate_idxs = unasked[mask]
    if candidate_idxs.size == 0:
        return None
    k = min(nn_neighbors, len(df))
    distances, neighbors = nn.kneighbors(profile_vec, n_neighbors=k)
    neighbors = neighbors[0]
    for n in neighbors:
        if n in candidate_idxs:
            return int(n)
    # fallback random among candidates
    return int(np.random.choice(candidate_idxs))

# -----------------------
# ADAPTIVE SURVEY
# -----------------------
def adaptive_survey(iterations=survey_iterations):
    asked_in_session = set()
    # Start with most popular unasked movie (highest vote_count among unasked)
    candidates = get_unasked_indices()
    if candidates.size == 0:
        print("No unasked movies left.")
        return
    first_idx = int(candidates[np.argmax(df.loc[candidates, "vote_count"].values)])
    asked_in_session.add(first_idx)
    _ = ask_rating_for_index(first_idx)

    for _ in range(iterations - 1):
        profile = build_user_profile()
        if profile is None:
            next_idx = int(np.random.choice(get_unasked_indices()))
        else:
            next_idx = get_best_unasked_candidate_by_profile(profile, excluded=asked_in_session)
        if next_idx is None:
            break
        asked_in_session.add(next_idx)
        _ = ask_rating_for_index(next_idx)
        # stop early if enough explicit numeric ratings collected
        numeric_ratings = [v for v in user_ratings.values() if v.get("preference") == "rating" and v.get("rating", 0) > 0]
        if len(numeric_ratings) >= min_rated_for_manual:
            print("Enough numeric ratings collected. Ending survey early.")
            break

# -----------------------
# RECOMMENDATIONS (direct to user)
# -----------------------
def generate_recommendations(top_k=5):
    profile = build_user_profile()
    if profile is None:
        print("No positive signals yet. Use the adaptive survey or manual rating to give some likes.")
        return []

    # get many neighbors and then score them by recency/popularity/similarity
    k = min(500, len(df))
    distances, neighbors = nn.kneighbors(profile, n_neighbors=k)
    distances = distances[0]
    neighbors = neighbors[0]

    seen_idxs = set()
    no_watch_idxs = set()
    for v in user_ratings.values():
        if v.get("watched"):
            seen_idxs.add(v["movie_idx"])
        if v.get("preference") == "no_watch":
            no_watch_idxs.add(v["movie_idx"])

    candidates = []
    sims = []
    years = []
    votes = []
    for dist, idx in zip(distances, neighbors):
        if idx in seen_idxs or idx in no_watch_idxs:
            continue
        candidates.append(idx)
        sims.append(max(0.0, 1.0 - dist))
        years.append(float(df.at[idx, "release_year"]))
        votes.append(float(df.at[idx, "vote_count"]))

    if not candidates:
        print("No available candidates to recommend (you may have rated/blocked many movies).")
        return []

    years = np.array(years)
    votes = np.array(votes)
    sims = np.array(sims)

    # normalize 0..1
    years_norm = (years - years.min()) / (years.max() - years.min() + 1e-9)
    votes_norm = (votes - votes.min()) / (votes.max() - votes.min() + 1e-9)

    final_scores = (WEIGHT_RECENCY * years_norm +
                    WEIGHT_POPULARITY * votes_norm +
                    WEIGHT_SIMILARITY * sims)

    order = np.argsort(-final_scores)[:top_k]
    selected_idxs = [int(candidates[i]) for i in order]

    recs = []
    for idx in selected_idxs:
        # compute similarity estimate (1 - cosine distance) quickly
        sim = 1.0 - nn.kneighbors(features[idx], n_neighbors=1, return_distance=True)[0][0][0]
        recs.append({
            "title": df.at[idx, "title"],
            "year": int(df.at[idx, "release_year"]),
            "vote_count": int(df.at[idx, "vote_count"]),
            "similarity_est": float(sim)
        })

    # Print recommendations
    print("\nRecommendations:")
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r['title']} ({r['year']})")

    return recs

# -----------------------
# MANUAL RATE BY TITLE
# -----------------------
def manual_rate_by_title():
    title_input = input("Enter movie title (or fragment): ").strip().lower()
    if not title_input:
        print("Empty input.")
        return
    matches = df[df["title"].str.lower().str.contains(title_input, na=False)]
    if matches.empty:
        print("No matches found.")
        return
    matches = matches.head(8)
    print("\nMatches:")
    for i, (idx, row) in enumerate(matches.iterrows(), 1):
        print(f"{i}) {row['title']} ({row['release_year']}) — votes: {int(row['vote_count'])}")
    sel = input("Select number (or 0 to cancel): ").strip()
    if not sel.isdigit():
        print("Cancelled.")
        return
    sel = int(sel)
    if sel == 0:
        return
    if not (1 <= sel <= len(matches)):
        print("Invalid selection.")
        return
    idx = int(matches.index[sel - 1])
    ask_rating_for_index(idx)

# -----------------------
# MAIN MENU
# -----------------------
def main_menu():
    while True:
        numeric_ratings_count = len([v for v in user_ratings.values() if v.get("preference") == "rating" and v.get("rating", 0) > 0])
        maybe_count = len([v for v in user_ratings.values() if v.get("preference") == "maybe_like"])
        no_watch_count = len([v for v in user_ratings.values() if v.get("preference") == "no_watch"])
        not_seen_count = len([v for v in user_ratings.values() if v.get("preference") == "not_seen"])
        print("\nMenu:")
        print("1) Adaptive survey (smart onboarding)")
        print(f"2) Generate recommendations (requires >= {min_rated_for_manual} numeric ratings) — you have {numeric_ratings_count}")
        print("3) Manual rate a movie/show (supports 0, 1-10, m, n)")
        print(f"4) Exit (preferences saved). Stats: numeric={numeric_ratings_count}, maybe_like={maybe_count}, no_watch={no_watch_count}, not_seen_saved={not_seen_count}")
        choice = input("Choose 1-4: ").strip()
        if choice == "1":
            adaptive_survey()
        elif choice == "2":
            if numeric_ratings_count >= min_rated_for_manual:
                generate_recommendations()
            else:
                print(f"Not enough numeric ratings. Please rate more movies (use the adaptive survey or manual rating).")
        elif choice == "3":
            manual_rate_by_title()
        elif choice == "4":
            print("Exiting — saving preferences.")
            save_user_ratings(user_ratings)
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main_menu()
