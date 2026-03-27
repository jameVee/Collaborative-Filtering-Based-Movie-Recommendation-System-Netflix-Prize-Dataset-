# Collaborative Filtering-Based Movie Recommendation System (Netflix Prize Dataset)

This repository contains a notebook-based recommender systems project that builds and evaluates an **implicit-feedback collaborative filtering model** using data from the Netflix Prize dataset.

The workflow includes:
- parsing user–movie interactions from Netflix ratings files,
- preparing train/test splits with warm-start evaluation,
- training an **ALS (Alternating Least Squares)** recommender,
- tuning hyperparameters with **Optuna**,
- evaluating with ranking metrics, and
- generating movie recommendations for a sample user profile.

## Repository Contents

- `project.ipynb` — end-to-end experimentation notebook.
- `requirements.txt` — Python dependencies.
- `Netflix Recommendation.pdf` — project report/documentation.

## Methodology Summary

The notebook follows this high-level pipeline:

1. **Data ingestion**
   - Reads ratings from a Netflix ratings text file (e.g., `datasets/combined_data_1.txt`).
   - Parses movie IDs, user IDs, ratings, and dates.

2. **Preprocessing**
   - Basic dataset diagnostics (users, items, density).
   - Train/test split with warm users.
   - Leave-one-out strategy for evaluation.
   - Sparse matrix construction with `polara` utilities.

3. **Model training**
   - Trains an implicit-feedback ALS model (`implicit` library).

4. **Hyperparameter optimization**
   - Uses `optuna` to search for better ALS parameters.

5. **Evaluation**
   - Computes common top-K ranking metrics:
     - **HR** (Hit Rate)
     - **MRR** (Mean Reciprocal Rank)
     - **NDCG** (Normalized Discounted Cumulative Gain)
     - **Coverage**

6. **Recommendation demo**
   - Adds sample interactions and produces recommended movie IDs.
   - Maps recommended IDs to movie titles for interpretation.

## Requirements

- Python 3.9+ (recommended)
- Dataset files from Netflix Prize (not included in this repository)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Expected Data Layout

The notebook references files such as:

- `datasets/combined_data_1.txt`
- `datasets/movie_titles.csv` (or equivalent title metadata file)

Create a local `datasets/` folder and place the required files there before running `project.ipynb`.

## How to Run

1. Clone the repository.
2. Create/activate a Python environment.
3. Install dependencies from `requirements.txt`.
4. Add Netflix dataset files into `datasets/`.
5. Open and run `project.ipynb` in Jupyter.

## Notes

- The notebook may require substantial RAM/CPU, depending on how many lines are parsed.
- You can reduce the parsed sample size (variable `N`) for faster experimentation.
- If you see BLAS/OpenBLAS threading warnings, limit BLAS threads for better performance (for example, set `OPENBLAS_NUM_THREADS=1`).
