from flask import Flask, render_template, request
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ----------------------------
# DATABASE SETUP
# ----------------------------
def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS clubs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        description TEXT,
        category TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        club_id INTEGER,
        event_name TEXT,
        date TEXT
    )
    """)

    # Insert sample data only once
    cursor.execute("SELECT COUNT(*) FROM clubs")
    if cursor.fetchone()[0] == 0:

        clubs = [
            ("Code Warriors Club",
             "Coding Programming Hackathons Competitive Python Development",
             "Technology"),

            ("Robotics Society",
             "Robotics IoT Automation Artificial Intelligence Hardware",
             "Technology"),

            ("Music & Drama Club",
             "Music Singing Acting Theatre Performance Cultural",
             "Cultural"),

            ("Photography Club",
             "Photography Editing Creativity DSLR Lightroom Art",
             "Creative")
        ]

        cursor.executemany(
            "INSERT INTO clubs (name, description, category) VALUES (?, ?, ?)",
            clubs
        )

        events = [
            (1, "Hackathon 2026", "10 March 2026"),
            (2, "Robo Race Competition", "18 March 2026"),
            (3, "Cultural Fest 2026", "25 March 2026")
        ]

        cursor.executemany(
            "INSERT INTO events (club_id, event_name, date) VALUES (?, ?, ?)",
            events
        )

    conn.commit()
    conn.close()


# ----------------------------
# ML RECOMMENDATION ENGINE
# ----------------------------
def get_recommendations(user_input):

    conn = sqlite3.connect("database.db")
    clubs_df = pd.read_sql_query("SELECT * FROM clubs", conn)
    events_df = pd.read_sql_query("SELECT * FROM events", conn)
    conn.close()

    # Vectorization
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(clubs_df["description"])

    user_vector = vectorizer.transform([user_input])

    similarity = cosine_similarity(user_vector, tfidf_matrix)

    top_indices = similarity.argsort()[0][-3:][::-1]

    recommended_clubs = clubs_df.iloc[top_indices]
    recommended_events = events_df[
        events_df["club_id"].isin(recommended_clubs["id"])
    ]

    return recommended_clubs.to_dict(orient="records"), \
           recommended_events.to_dict(orient="records")


# ----------------------------
# ROUTES
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():

    selected_interests = request.form.getlist("interests")

    if not selected_interests:
        return render_template("index.html")

    user_input = " ".join(selected_interests)

    clubs, events = get_recommendations(user_input)

    return render_template(
        "index.html",
        clubs=clubs,
        events=events
    )


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True)