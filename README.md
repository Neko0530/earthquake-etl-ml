# Earthquake Project (Python + SQL + ML)

A simple end-to-end project in **one file** (`main.py`):

1. Get recent earthquakes from the **USGS API** (free, no key).
2. Run three **simple machine-learning** models:
   - **KMeans** (clustering): groups the earthquakes into 5 regions by location.
   - **Linear Regression** (prediction): checks whether depth can predict magnitude.
   - **Logistic Regression** (classification): predicts light (<5.0) vs moderate (5.0+).
3. Save everything to a **SQLite** database on your PC (`earthquakes.db`).
4. Run a few **SQL** queries and print the results.
5. Draw a map of the earthquakes, coloured by cluster (`earthquakes_map.png`).

## How to run (VS Code)

1. Open this folder: `File > Open Folder…`
2. In the terminal (`` Ctrl+` ``):
   ```bash
   pip install -r requirements.txt
   python main.py
   ```

If there's no internet, it automatically uses the included `sample_feed.geojson`
so it still runs.

## The machine learning, in plain words

- **KMeans (clustering):** an *unsupervised* model. You give it the latitude and
  longitude of every quake and ask for 5 groups; it finds which quakes are near
  each other. On the map these groups line up with real seismic zones (the
  Americas, the west Pacific, the mid-ocean ridges).
- **Linear Regression (prediction):** a *supervised* model. It tries to predict
  magnitude from depth and reports an **R-squared** score. Here the score is very
  low, which is the honest and correct finding: for these quakes, depth alone
  does **not** predict magnitude. Showing that is good data science.
- **Logistic Regression (classification):** a *supervised* model. It splits the
  data into training and test sets, learns to label a quake as light or moderate
  from its depth and location, then reports **accuracy** on the test set (data it
  never saw while training). The score is modest here, because depth and location aren't
  strong predictors of magnitude, which is again an honest result worth stating.

## Files

| File | What it is |
|------|------------|
| `main.py` | the whole project |
| `sample_feed.geojson` | backup data (used only if the API is unreachable) |
| `requirements.txt` | the libraries needed |
| `earthquakes.db` | created when you run it; open it with the VS Code SQLite extension |
| `earthquakes_map.png` | created when you run it |

Data from the U.S. Geological Survey (USGS).
