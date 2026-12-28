"""
Earthquake project (Python + SQL + simple ML).

Gets recent earthquakes from the USGS API, saves them into a local SQLite
database, runs some SQL queries, applies three simple machine-learning models,
and draws a map. Run it with:

    python main.py
"""
import json
import sqlite3
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DB = HERE / "earthquakes.db"
SAMPLE = HERE / "sample_feed.geojson"
API = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_week.geojson"


# Falls back to the bundled sample feed when the USGS API can't be reached.
def get_data():
    try:
        with urllib.request.urlopen(API, timeout=30) as response:
            print("Downloaded live data from USGS.")
            return json.load(response)
    except Exception as error:
        print("Live download failed, using sample file instead:", error)
        return json.loads(SAMPLE.read_text(encoding="utf-8"))


def to_table(data):
    rows = []
    for quake in data["features"]:
        props = quake["properties"]
        longitude, latitude, depth = quake["geometry"]["coordinates"]
        rows.append({
            "place": props["place"],
            "magnitude": props["mag"],
            "depth_km": depth,
            "latitude": latitude,
            "longitude": longitude,
            "date": pd.to_datetime(props["time"], unit="ms").strftime("%Y-%m-%d"),
            "country": props["place"].split(",")[-1].strip(),
        })
    return pd.DataFrame(rows)


def run_ml(df):
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import train_test_split

    # Five regions is arbitrary; it just has to be small enough to read on the map.
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(df[["latitude", "longitude"]])
    print("\n--- ML 1: earthquake clusters (KMeans, grouped by location) ---")
    summary = df.groupby("cluster").agg(
        events=("magnitude", "size"),
        avg_magnitude=("magnitude", "mean"),
    ).round(2)
    print(summary.to_string())

    # Does depth predict magnitude? (Spoiler: barely, and that is the point.)
    reg = LinearRegression().fit(df[["depth_km"]], df["magnitude"])
    r2 = reg.score(df[["depth_km"]], df["magnitude"])
    guess = reg.predict(pd.DataFrame({"depth_km": [50]}))[0]
    print("\n--- ML 2: predict magnitude from depth (Linear Regression) ---")
    print(f"R-squared: {r2:.3f}  (1.0 = perfect, 0 = depth tells us nothing)")
    print(f"Predicted magnitude at 50 km depth: {guess:.2f}")

    # Light (<5.0) vs moderate (>=5.0).
    df["is_moderate"] = (df["magnitude"] >= 5.0).astype(int)
    features = df[["depth_km", "latitude", "longitude"]]
    X_train, X_test, y_train, y_test = train_test_split(
        features, df["is_moderate"], test_size=0.3, random_state=42)
    clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    print("\n--- ML 3: classify light vs moderate quake (Logistic Regression) ---")
    print(f"Accuracy on unseen test data: {accuracy:.0%}")

    return df


def save_to_sql(df):
    connection = sqlite3.connect(DB)
    df.to_sql("earthquakes", connection, if_exists="replace", index=False)
    connection.close()
    print(f"\nSaved {len(df)} earthquakes to {DB.name}")


def run_queries():
    queries = {
        "Summary":
            "SELECT COUNT(*) AS events, ROUND(AVG(magnitude), 2) AS avg_mag, "
            "MAX(magnitude) AS biggest FROM earthquakes",
        "Top 5 strongest":
            "SELECT magnitude, place FROM earthquakes ORDER BY magnitude DESC LIMIT 5",
        "Most active countries":
            "SELECT country, COUNT(*) AS events FROM earthquakes "
            "GROUP BY country ORDER BY events DESC LIMIT 5",
    }
    connection = sqlite3.connect(DB)
    for title, sql in queries.items():
        print(f"\n--- {title} ---")
        print(pd.read_sql(sql, connection).to_string(index=False))
    connection.close()


# Scatter of every quake, coloured by its KMeans cluster.
def make_chart(df):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed - skipping chart. Run: pip install matplotlib)")
        return

    plt.figure(figsize=(11, 6))
    points = plt.scatter(df["longitude"], df["latitude"],
                         s=df["magnitude"] ** 2 * 3, c=df["cluster"], cmap="tab10")
    plt.colorbar(points, label="Cluster")
    plt.title("Earthquakes grouped into regions by KMeans (dot size = magnitude)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.savefig(HERE / "earthquakes_map.png", dpi=120, bbox_inches="tight")
    print("\nSaved chart: earthquakes_map.png")


if __name__ == "__main__":
    data = get_data()
    table = to_table(data)
    table = run_ml(table)
    save_to_sql(table)
    run_queries()
    make_chart(table)
