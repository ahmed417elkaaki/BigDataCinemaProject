# Run this cell AFTER the ALS training cell (the one that creates als_model).
# It exports only the compact model factors and movie metadata needed by app.py.
from pathlib import Path
import shutil

EXPORT_DIR = Path("/content/cinematch_streamlit/model")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

movies.select("movieId", "title", "genres").toPandas().to_csv(EXPORT_DIR / "movies.csv", index=False)
als_model.itemFactors.select("id", "features").toPandas().to_csv(EXPORT_DIR / "item_factors.csv", index=False)
als_model.userFactors.select("id", "features").toPandas().to_csv(EXPORT_DIR / "user_factors.csv", index=False)

# Keep MovieLens history so existing-user recommendations can exclude already-rated films.
# Spark writes this as multiple CSV part files to avoid collecting 25M rows into Pandas.
ratings.select("userId", "movieId").write.mode("overwrite").option("header", True).csv(str(EXPORT_DIR / "user_ratings"))

print("Export complete:", EXPORT_DIR)
print("Files:", [p.name for p in EXPORT_DIR.iterdir()])

# Download the model folder as a ZIP, then extract it beside app.py on your computer.
shutil.make_archive("/content/cinematch_model", "zip", "/content/cinematch_streamlit")
from google.colab import files
files.download("/content/cinematch_model.zip")
