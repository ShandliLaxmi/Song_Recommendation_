# 🎵 Song Recommender System

A Spotify-inspired music recommendation web app powered by **cosine similarity** on audio features from the Spotify Tracks Dataset. Built with Streamlit.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔍 Song Search | Searchable dropdown across entire catalogue |
| 🎤 Artist Filter | Filter songs by a specific artist before searching |
| 🎚️ Recommendation Slider | Choose 5–20 recommendations per query |
| 📊 Dataset Statistics | Total songs, artists, avg popularity & danceability |
| 🔥 Top Popular Songs | Charts panel showing the most-played tracks |
| ⬇️ CSV Export | Download recommendations for any query |
| ⚡ Cached Loading | `@st.cache_resource` keeps data in memory between reruns |

---

## 🧠 How It Works

1. **Audio features** extracted per track: `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `popularity`
2. Features **standardised** with `StandardScaler`
3. A full **cosine similarity matrix** is precomputed and saved to `similarity.pkl`
4. At query time the engine ranks all tracks by similarity score and returns the top-N, excluding duplicates

---

## 📁 Folder Structure

```
Song-Recommender/
│
├── app.py              ← Streamlit application (main entry point)
├── music_df.pkl        ← Preprocessed song DataFrame  ← YOU MUST ADD THIS
├── similarity.pkl      ← Precomputed cosine-similarity matrix  ← YOU MUST ADD THIS
├── requirements.txt    ← Python dependencies
├── README.md
│
└── assets/
    └── styles.css      ← Additional CSS (optional — styles are also inlined)
```

> ⚠️ `music_df.pkl` and `similarity.pkl` are **not included** in this repo because of their size. Generate them by running `Song_recommender.py` against your `songdataset.csv`.

---

## 🚀 Running Locally

### Prerequisites

- Python 3.9 or later
- `music_df.pkl` and `similarity.pkl` in the project root

### Steps

```bash
# 1. Clone / download this repository
cd Song-Recommender

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**.

---

## ☁️ Deployment

### 1 — Streamlit Community Cloud *(free, easiest)*

1. Push this folder to a **public GitHub repository**.
2. Include `music_df.pkl` and `similarity.pkl` (use [Git LFS](https://git-lfs.com/) if files are > 100 MB).
3. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
4. Select your repo, branch, and set **Main file path** to `app.py`.
5. Click **Deploy** — Streamlit installs `requirements.txt` automatically.

### 2 — Render *(free tier available)*

1. Push to GitHub (public or private).
2. Go to [render.com](https://render.com) → **New** → **Web Service**.
3. Connect your GitHub repo.
4. Set the following:

| Field | Value |
|---|---|
| Environment | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` |

5. Click **Create Web Service**.

### 3 — Railway *(simple, generous free tier)*

1. Install the Railway CLI: `npm i -g @railway/cli`
2. From the project root:

```bash
railway login
railway init          # creates a new project
railway up            # deploys your code
```

3. In the Railway dashboard → **Variables**, add:

```
PORT=8501
```

4. In **Settings → Start Command**:

```
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

---

## 📦 Dependencies

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
```

---

## 🗂️ Generating the Model Files

If you need to recreate the pickle files from scratch:

```bash
# Ensure songdataset.csv is in the same directory
python Song_recommender.py
# Outputs: music_df.pkl, similarity.pkl
```

---

## 📄 License

MIT — free to use, modify, and distribute.
