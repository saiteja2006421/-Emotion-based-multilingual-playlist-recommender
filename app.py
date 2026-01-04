from flask import Flask, render_template, request, redirect, url_for, jsonify, session
import cv2
import numpy as np
from deepface import DeepFace
import requests
from mtcnn import MTCNN
import sqlite3, os, base64, time, random

# ---------- APP CONFIG ----------
app = Flask(__name__)
app.secret_key = "your_secret_key"

# ---------- DATABASE SETUP ----------
DB_FILE = "users.db"

def init_db():
    if not os.path.exists(DB_FILE):
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        """)
        conn.commit()
        conn.close()

init_db()

# ---------- SPOTIFY CONFIG ----------
SPOTIFY_CLIENT_ID = "968488de8a2442eebe98607102920b20"
SPOTIFY_CLIENT_SECRET = "4a49520e32664ea2a12056b9f84eb8aa"
SPOTIFY_TOKEN = None
SPOTIFY_TOKEN_EXPIRES = 0


def get_spotify_token():
    """Fetches and caches Spotify API token"""
    global SPOTIFY_TOKEN, SPOTIFY_TOKEN_EXPIRES
    if SPOTIFY_TOKEN and time.time() < SPOTIFY_TOKEN_EXPIRES:
        return SPOTIFY_TOKEN

    auth_str = f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}"
    b64_auth = base64.b64encode(auth_str.encode()).decode()

    headers = {"Authorization": f"Basic {b64_auth}"}
    data = {"grant_type": "client_credentials"}

    response = requests.post("https://accounts.spotify.com/api/token", headers=headers, data=data)
    if response.status_code != 200:
        print("⚠ Failed to get Spotify token:", response.text)
        return None

    token_data = response.json()
    SPOTIFY_TOKEN = token_data["access_token"]
    SPOTIFY_TOKEN_EXPIRES = time.time() + token_data["expires_in"] - 30
    print("✅ Spotify token refreshed.")
    return SPOTIFY_TOKEN


# ---------- EMOTION DETECTION (Optimized) ----------
last_emotion = None
stable_emotion = None
emotion_stability_counter = 0
STABILITY_THRESHOLD = 3  # frames needed to confirm emotion stability


def preprocess_frame(frame):
    """Normalize lighting and contrast for better detection."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def detect_emotion_from_frame(frame):
    """Detects and stabilizes emotion."""
    global last_emotion, stable_emotion, emotion_stability_counter

    try:
        processed_frame = preprocess_frame(frame)
        result = DeepFace.analyze(
            processed_frame,
            actions=['emotion'],
            detector_backend='retinaface',  # More robust than MTCNN
            enforce_detection=False
        )

        emotion = result[0]['dominant_emotion'] if isinstance(result, list) else result['dominant_emotion']

        # Stabilize emotion output
        if emotion == last_emotion:
            emotion_stability_counter += 1
        else:
            emotion_stability_counter = 0
            last_emotion = emotion

        if emotion_stability_counter >= STABILITY_THRESHOLD:
            stable_emotion = emotion

        return stable_emotion or emotion

    except Exception as e:
        print("⚠ Emotion detection error:", e)
        return "neutral"


# ---------- MIXED PLAYLIST GENERATION ----------
def generate_mixed_playlist(emotion):
    """Generates a Telugu + Hindi + English mixed playlist based on emotion."""
    token = get_spotify_token()
    if not token:
        return []

    headers = {"Authorization": f"Bearer {token}"}

    # Define moods + language-based keywords
    mood_keywords = {
        "happy": ["feel good", "party", "energetic", "love"],
        "sad": ["heartbreak", "slow", "melancholy", "emotional"],
        "angry": ["power", "rock", "metal", "intense"],
        "surprise": ["pop hits", "new releases", "fun"],
        "fear": ["calm", "relax", "ambient", "soothing"],
        "neutral": ["chill", "focus", "study", "soft"]
    }

    languages = ["Telugu", "Hindi", "English"]

    # Pick relevant keywords
    mood_terms = mood_keywords.get(emotion.lower(), mood_keywords["neutral"])

    # Collect mixed tracks
    all_tracks = []

    for lang in languages:
        query = f"{emotion} {random.choice(mood_terms)} {lang} music"
        params = {"q": query, "type": "track", "limit": 5}
        response = requests.get("https://api.spotify.com/v1/search", headers=headers, params=params)
        if response.status_code == 200:
            data = response.json()
            for item in data.get("tracks", {}).get("items", []):
                all_tracks.append({
                    "title": item["name"],
                    "artist": item["artists"][0]["name"],
                    "album_image": item["album"]["images"][0]["url"] if item["album"]["images"] else "",
                    "preview_url": item.get("preview_url"),
                    "spotify_url": item["external_urls"]["spotify"]
                })

    # Shuffle and limit total tracks
    random.shuffle(all_tracks)
    return all_tracks[:15]


# ---------- ROUTES ----------
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        if request.is_json:
            data = request.get_json()
            username = data.get("username")
            password = data.get("password")
        else:
            username = request.form.get("username")
            password = request.form.get("password")

        if not username or not password:
            return jsonify({"status": "error", "message": "Please enter both username and password."}), 400

        try:
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            return jsonify({"status": "success", "message": "User created successfully!"}), 200
        except sqlite3.IntegrityError:
            return jsonify({"status": "error", "message": "Username already exists."}), 400

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
        user = c.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("index"))
        return "Invalid credentials."
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    session.pop("last_emotion", None)
    session.pop("last_playlist", None)
    return redirect(url_for("home"))


@app.route("/index")
def index():
    if "user" not in session:
        return redirect(url_for("login"))

    last_emotion = session.get("last_emotion")
    last_playlist = session.get("last_playlist")

    return render_template("index.html", last_emotion=last_emotion, last_playlist=last_playlist)


@app.route("/detect_emotion", methods=["POST"])
def detect_emotion():
    """Detects emotion from webcam frame and auto-updates playlist."""
    if "frame" not in request.files:
        return jsonify({"error": "No frame provided"}), 400

    file = request.files["frame"]
    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    emotion = detect_emotion_from_frame(frame)
    session["last_emotion"] = emotion

    # Auto-generate mixed playlist when emotion stabilizes
    playlist = generate_mixed_playlist(emotion)
    session["last_playlist"] = playlist

    return jsonify({"emotion": emotion, "tracks": playlist})


# ---------- RUN ----------
if __name__ == "__main__":
    app.run(debug=True)