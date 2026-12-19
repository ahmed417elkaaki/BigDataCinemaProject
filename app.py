import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
RATINGS_FILE = DATA_DIR / "new_user_ratings.json"
MOVIES_FILE = MODEL_DIR / "movies.csv"
ITEM_FACTORS_FILE = MODEL_DIR / "item_factors.csv"
USER_FACTORS_FILE = MODEL_DIR / "user_factors.csv"
USER_RATINGS_DIR = MODEL_DIR / "user_ratings"

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

@st.cache_data
def load_assets():
    required = [MOVIES_FILE, ITEM_FACTORS_FILE, USER_FACTORS_FILE]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Model files are missing: " + ", ".join(missing) +
            ". Run the export cell in the Colab notebook and place the files in the model/ folder."
        )
    movies = pd.read_csv(MOVIES_FILE)
    item_factors = pd.read_csv(ITEM_FACTORS_FILE)
    user_factors = pd.read_csv(USER_FACTORS_FILE)
    rating_parts = sorted(USER_RATINGS_DIR.glob("*.csv")) if USER_RATINGS_DIR.exists() else []
    user_ratings = pd.concat([pd.read_csv(part) for part in rating_parts], ignore_index=True) if rating_parts else pd.DataFrame(columns=["userId", "movieId"])
    item_factors["features"] = item_factors["features"].apply(parse_vector)
    user_factors["features"] = user_factors["features"].apply(parse_vector)
    movies["movieId"] = movies["movieId"].astype(int)
    item_factors["id"] = item_factors["id"].astype(int)
    user_factors["id"] = user_factors["id"].astype(int)
    return movies, item_factors, user_factors, user_ratings

def parse_vector(value):
    if isinstance(value, list):
        return np.asarray(value, dtype=np.float64)
    # CSV exports store vectors as strings such as "[0.1, 0.2, ...]".
    return np.asarray(json.loads(value), dtype=np.float64)

def read_new_ratings():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not RATINGS_FILE.exists():
        return {"users": {}}
    try:
        with RATINGS_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "users" not in data:
            return {"users": {}}
        return data
    except (json.JSONDecodeError, OSError):
        st.error("The ratings JSON file could not be read. Check its format before continuing.")
        return {"users": {}}

def write_new_ratings(data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = RATINGS_FILE.with_suffix(".tmp")
    with temp_file.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    temp_file.replace(RATINGS_FILE)

def movie_label(row):
    return f"{row['title']}  ·  {row['genres']}"

def get_movie_id_from_label(label, movies):
    return int(movies.loc[movies["display_label"] == label, "movieId"].iloc[0])

def recommend_from_vector(vector, item_factors, seen_ids, n=10):
    """Rank unseen movies by the ALS user-item dot product."""
    seen = set(map(int, seen_ids))
    available = item_factors[~item_factors["id"].isin(seen)].copy()
    if available.empty:
        return pd.DataFrame(columns=["title", "genres", "predicted_rating"])

    matrix = np.vstack(available["features"].to_numpy())
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            f"Factor dimension mismatch: items have {matrix.shape[1]} "
            f"features but the user profile has {vector.shape[0]}."
        )

    # Rank using the unrounded ALS score. Clip only the displayed rating;
    # clipping before sorting creates artificial ties at 5.00.
    available["raw_prediction"] = matrix @ vector
    result = available.nlargest(int(n), "raw_prediction")[
        ["id", "raw_prediction"]
    ]
    result = result.merge(
        movies_df[["movieId", "title", "genres"]],
        left_on="id",
        right_on="movieId",
        how="inner",
    )
    result["predicted_rating"] = (
        result["raw_prediction"].clip(0.5, 5.0).round(2)
    )
    return result[["title", "genres", "predicted_rating"]].reset_index(drop=True)


def infer_new_user_vector(
    user_ratings, item_factors, regularization=0.10, max_iter=2000
):
    """
    Estimate a new user's ALS latent vector with non-negative ridge regression.

    The trained Spark ALS model was fitted with nonnegative=True, so the
    inferred guest vector must obey the same constraint. The previous
    unconstrained solve could produce negative factors and badly distort
    recommendations. Spark ALS scales its user-factor regularizer by the
    number of observations for that user, so the same scaling is applied here.
    """
    factor_lookup = {
        int(row.id): np.asarray(row.features, dtype=np.float64)
        for row in item_factors.itertuples()
    }
    usable = [
        (int(mid), float(rating))
        for mid, rating in user_ratings.items()
        if int(mid) in factor_lookup
        and np.isfinite(float(rating))
        and 0.5 <= float(rating) <= 5.0
    ]
    if len(usable) < 5:
        raise ValueError(
            "Please rate at least 5 movies available in the trained model. "
            "More ratings (around 10–15) will make the profile more reliable."
        )

    X = np.vstack([factor_lookup[mid] for mid, _ in usable])
    y = np.asarray([rating for _, rating in usable], dtype=np.float64)

    # Non-negative least squares with L2 regularization, solved by
    # multiplicative updates. This avoids adding SciPy as a dependency.
    lam = float(regularization) * len(usable)
    gram = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float64)
    rhs = X.T @ y
    vector = np.maximum(np.mean(X, axis=0), 1e-8)

    for _ in range(int(max_iter)):
        denominator = gram @ vector + 1e-12
        updated = vector * np.maximum(rhs, 0.0) / denominator
        if np.linalg.norm(updated - vector) <= 1e-8 * (
            1.0 + np.linalg.norm(vector)
        ):
            vector = updated
            break
        vector = updated

    if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) < 1e-10:
        raise ValueError(
            "The ratings did not produce a stable profile. "
            "Try rating more movies with a wider range of preferences."
        )
    return vector

try:
    movies_df, item_factors_df, user_factors_df, user_ratings_df = load_assets()
except Exception as exc:
    st.title("🎬 CineMatch")
    st.error(str(exc))
    st.info("Expected files: model/movies.csv, model/item_factors.csv and model/user_factors.csv")
    st.stop()

movies_df["display_label"] = movies_df.apply(movie_label, axis=1)

st.title("🎬 CineMatch")
st.caption("Personalized movie recommendations powered by Apache Spark ALS")
existing_tab, new_tab = st.tabs(["Existing MovieLens user", "New user"])

with existing_tab:
    st.subheader("Get recommendations using a MovieLens user ID")
    st.write("This mode uses the user factors learned when the ALS model was trained.")
    valid_ids = set(user_factors_df["id"].astype(int))
    user_id = st.number_input("MovieLens user ID", min_value=1, value=1, step=1)
    count = st.slider("Number of recommendations", 5, 20, 10, key="existing_count")
    if st.button("Recommend movies", key="existing_recommend"):
        uid = int(user_id)
        match = user_factors_df[user_factors_df["id"] == uid]
        if match.empty:
            st.warning("This user ID was not included in the trained model. Try another ID or use the New user tab.")
        else:
            vector = match.iloc[0]["features"]
            seen = user_ratings_df.loc[user_ratings_df["userId"] == uid, "movieId"].astype(int).tolist()
            result = recommend_from_vector(vector, item_factors_df, seen_ids=seen, n=count)
            st.dataframe(result, use_container_width=True, hide_index=True)

with new_tab:
    st.subheader("Create a profile and rate movies")
    st.write("Your ratings are saved locally in data/new_user_ratings.json. Rate at least five movies to get started; 10–15 ratings usually give a more useful profile.")
    saved = read_new_ratings()
    user_names = list(saved["users"].keys())
    choice = st.radio("Profile", ["Create a new profile", "Use an existing new-user profile"], horizontal=True)
    if choice == "Create a new profile":
        display_name = st.text_input("Your name or nickname", placeholder="e.g. Ahmed")
        if st.button("Create profile"):
            if not display_name.strip():
                st.warning("Enter a name or nickname first.")
            else:
                new_id = "guest_" + uuid.uuid4().hex[:8]
                saved["users"][new_id] = {"name": display_name.strip(), "ratings": {}, "created_at": datetime.now(timezone.utc).isoformat()}
                write_new_ratings(saved)
                st.session_state["active_guest"] = new_id
                st.success(f"Profile created. Your profile ID is {new_id}")
                st.rerun()
    else:
        if not user_names:
            st.info("No new-user profiles have been created yet.")
        else:
            selected = st.selectbox("Choose your profile", user_names, format_func=lambda x: f"{saved['users'][x].get('name', x)} ({x})")
            st.session_state["active_guest"] = selected

    active_id = st.session_state.get("active_guest")
    if active_id and active_id in saved["users"]:
        profile = saved["users"][active_id]
        st.markdown(f"**Active profile:** {profile.get('name', active_id)} · `{active_id}`")
        search = st.text_input("Find a movie to rate", placeholder="Search by title")
        candidates = movies_df[movies_df["title"].str.contains(search, case=False, na=False)] if search.strip() else movies_df.head(0)
        if not candidates.empty:
            selected_label = st.selectbox("Movie", candidates["display_label"].head(100).tolist())
            rating = st.slider("Your rating", 0.5, 5.0, 4.0, 0.5, key="new_rating")
            if st.button("Save rating"):
                mid = str(get_movie_id_from_label(selected_label, movies_df))
                profile["ratings"][mid] = float(rating)
                profile["updated_at"] = datetime.now(timezone.utc).isoformat()
                write_new_ratings(saved)
                st.success("Rating saved to JSON.")
                st.rerun()
        elif search.strip():
            st.info("No matching movie found.")

        ratings_map = profile.get("ratings", {})
        st.write(f"**Movies rated:** {len(ratings_map)}")
        if ratings_map:
            rated = movies_df[movies_df["movieId"].isin([int(x) for x in ratings_map])][["movieId", "title", "genres"]].copy()
            rated["Your rating"] = rated["movieId"].map(lambda x: ratings_map.get(str(int(x))))
            st.dataframe(rated.drop(columns=["movieId"]), use_container_width=True, hide_index=True)
            if st.button("Clear all my ratings", type="secondary"):
                profile["ratings"] = {}
                write_new_ratings(saved)
                st.rerun()
        count_new = st.slider("Number of recommendations", 5, 20, 10, key="new_count")
        if st.button("Generate my recommendations", type="primary"):
            try:
                vector = infer_new_user_vector(ratings_map, item_factors_df)
                recommendations = recommend_from_vector(vector, item_factors_df, ratings_map.keys(), count_new)
                st.success("Recommendations generated from your saved ratings. Predicted ratings are estimates, not certainty or confidence scores.")
                st.dataframe(recommendations, use_container_width=True, hide_index=True)
            except ValueError as exc:
                st.warning(str(exc))

st.divider()
st.caption("University project demo · ALS collaborative filtering · New-user ratings stored in JSON")
