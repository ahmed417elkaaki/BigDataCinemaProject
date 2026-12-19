# CineMatch — Streamlit app

## 1. Train and export the model in Colab
1. Run the CineMatch Colab notebook through the ALS training cell.
2. Run the code in `COLAB_EXPORT_CELL.py` as a new Colab cell (copy/paste its contents).
3. Download `cinematch_model.zip` and extract it. It contains a `model/` folder.
4. Copy that `model/` folder into this project, beside `app.py` (replace the empty `model/` folder).

Expected structure:

```
CineMatch_Streamlit/
  app.py
  requirements.txt
  data/
    new_user_ratings.json
  model/
    movies.csv
    item_factors.csv
    user_factors.csv
    user_ratings/       # Spark CSV part files
```

## 2. Run locally
Use Python 3.10 or newer:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## How recommendations work
- Existing MovieLens users: the app loads the ALS user factor and excludes movies in that user’s exported rating history.
- New users: ratings are saved in `data/new_user_ratings.json`. After at least three ratings, ridge-regularized least squares estimates a user latent vector from the trained movie factors. The app then ranks movies the new user has not rated.
- The JSON file is local to the machine running Streamlit. For a hosted multi-user deployment, replace it with a database or shared storage.

## Important notes
- The Colab notebook's quick-demo model is trained on a 4% sample. Use `USE_FULL_DATASET = True` for the final 25M-data demonstration if your runtime has enough memory and time.
- The export includes the user/movie interaction history as Spark-written CSV part files so the app can filter out previously rated movies. This export is sizable because MovieLens 25M contains 25 million interactions.
- This app uses Spark-trained ALS factors but runs the interactive recommendation calculations with NumPy/Pandas. Spark is used for the large-scale training and processing stage in Colab.
