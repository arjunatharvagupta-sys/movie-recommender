# Movie Recommender

A content-based movie recommender that runs in your terminal. It learns your taste from a short adaptive survey, then ranks a TMDB catalog by a blend of similarity, recency, and popularity.

No API keys, no server — just pandas, scikit-learn, and a 12-question conversation.

## How it works

1. **Build a feature space.** Genres, keywords, language, and status are run through TF-IDF (5,000 features). Runtime, vote average, vote count, and release year are standard-scaled. The two matrices are hstacked into one sparse feature matrix.
2. **Learn from you.** The survey shows the most popular movie it hasn't asked about yet — 12 rounds of "rate 1–10", "maybe", "won't watch", or "haven't seen". Every answer is saved to `user_ratings.json`, including the "haven't seen" ones, so the survey never repeats itself and can resume later.
3. **Build a profile.** Positive ratings become a weighted centroid; a nearest-neighbours model turns that into similarity estimates against the whole catalog.
4. **Rank.** Final score is `0.70 × recency + 0.20 × popularity + 0.10 × similarity`, so suggestions lean toward films you can actually find and talk about, filtered by your taste.

Filters: English-language, non-animated, non-adult, and anything you marked "won't watch".

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `TMDB_movie_dataset_v11.csv` from [TMDB's daily export](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-daily-updated) and drop it in this folder, then:

```bash
python main.py
```

The dataset is not committed here — it is several hundred megabytes. The script expects the CSV in the working directory and reads `user_ratings.json` next to it.

Menu:

```
1) Adaptive survey (smart onboarding)
2) Generate recommendations (requires >= 15 numeric ratings)
3) Manual rate a movie/show
4) Exit (preferences saved)
```

## Two versions, one repo

This repo merges two folders that were the same program at different points in its life. `main.py` is the newer, tuned version; the earlier one is kept in `legacy/` so the progression is visible.

| | `legacy/v4_adaptive_knn_recommender.py` | `main.py` (v5) |
|---|---|---|
| Scoring weights | 0.70 recency / 0.25 popularity / 0.05 similarity | 0.70 / 0.20 / 0.10 |
| Genre + keyword tokens | Comma-separated strings fed to TF-IDF | Commas normalised to spaces, so each genre is a token |
| Animation filter | Case-sensitive-ish `"Animation"` substring | Case-insensitive `animation` in genres or `animated` in keywords |
| Undated releases | Year 1900 | Year 2025 |
| Recommendations shown | 20 | 5 |

`main.py` is the one to run. The v4 file still works if you point it at the same CSV.

## Files

| File | What it is |
|---|---|
| `main.py` | The recommender (v5) |
| `legacy/v4_adaptive_knn_recommender.py` | Earlier revision, kept for reference |
| `user_ratings.json` | Saved preference state — sample ratings from a real session, and the format the script writes back |
| `requirements.txt` | numpy, pandas, scipy, scikit-learn |

## Notes

- Every response is written to disk immediately, so you can quit mid-survey and pick it up later.
- `TMDB_movie_dataset_v11.csv` is third-party data and is subject to TMDB's terms.
