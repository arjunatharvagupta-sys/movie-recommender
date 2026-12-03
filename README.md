# Movie Recommender

A content-based movie recommender written in Python. It learns your taste from a short adaptive survey, then ranks a TMDB catalog by a blend of similarity, recency, and popularity.

No API keys, no server — just numpy, pandas, scipy, scikit-learn, and a 12-question conversation.

## How it works

1. **Build a feature space.** Genres, keywords, language, and status are run through TF-IDF (5,000 features). Vote average, vote count, runtime, revenue, and release year are standard-scaled. The two matrices are hstacked into one sparse feature matrix.
2. **Learn from you.** The survey opens with the most popular film it hasn't asked you about yet, then works through the unasked films closest to your current profile — up to 12 rounds of "rate 1–10", "maybe", "won't watch", or "haven't seen", stopping early once you have 15 numeric ratings. Every answer is saved to `user_ratings.json`, including the "haven't seen" ones, so the survey never repeats itself and can resume later.
3. **Build a profile.** Positive answers — ratings and maybe-likes — become a weighted centroid, where higher ratings and more popular films pull harder; the nearest-neighbours model then finds the 500 closest films in that space.
4. **Rank.** Final score is `0.70 × recency + 0.20 × popularity + 0.10 × similarity`, so suggestions lean toward films you can actually find and talk about, filtered by your taste. The five highest-scoring titles are printed with their release year.

Filters: English-language, non-animated, non-adult, and anything you marked "won't watch"; recommendations also skip films you have already rated.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `TMDB_movie_dataset_v11.csv` from [TMDB's daily export](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-daily-updated) and drop it in this folder. Then start the program from a terminal:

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

## Files

| File | What it is |
|---|---|
| `main.py` | The recommender |
| `user_ratings.json` | Saved preference state — sample ratings from a real session, and the format the script writes back |
| `requirements.txt` | numpy, pandas, scipy, scikit-learn |

## Notes

- Every response is written to disk immediately, so you can quit mid-survey and pick it up later.
- `TMDB_movie_dataset_v11.csv` is third-party data and is subject to TMDB's terms.
- `user_ratings.json` keys each film by its row index in the CSV you loaded, so re-downloading the daily export can silently re-point saved ratings at different films. Keep the same file, or re-rate after replacing it.
