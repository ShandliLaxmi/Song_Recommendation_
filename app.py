#!/usr/bin/env python
# coding: utf-8
"""
Song Recommender System — Streamlit App
Spotify-inspired UI with cosine-similarity based recommendations.
"""

import streamlit as st
import pandas as pd
import pickle
import time
import os

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎵 Song Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS Injection ─────────────────────────────────────────────────────────────
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "styles.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Inline fallback styles (always applied)
st.markdown("""
<style>
/* ── Imports ── */
@import url('https://fonts.googleapis.com/css2?family=Circular+Std:wght@400;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark gradient background ── */
.stApp {
    background: linear-gradient(135deg, #0d0d0d 0%, #121212 40%, #1a1a2e 100%);
    color: #e8e8e8;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111111 0%, #1a1a1a 100%);
    border-right: 1px solid #282828;
}
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #1DB954;
}

/* ── Hero header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(180deg, rgba(29,185,84,0.08) 0%, transparent 100%);
    border-radius: 16px;
    margin-bottom: 2rem;
}
.hero-header h1 {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg, #1DB954 0%, #4ade80 50%, #1DB954 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin: 0;
}
.hero-header p {
    color: #b3b3b3;
    font-size: 1.05rem;
    margin-top: 0.5rem;
}

/* ── Stat cards ── */
.stat-grid { display: flex; gap: 1rem; margin-bottom: 2rem; flex-wrap: wrap; }
.stat-card {
    flex: 1;
    min-width: 140px;
    background: #181818;
    border: 1px solid #282828;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: border-color 0.2s;
}
.stat-card:hover { border-color: #1DB954; }
.stat-card .stat-value {
    font-size: 2rem;
    font-weight: 700;
    color: #1DB954;
    line-height: 1;
}
.stat-card .stat-label {
    font-size: 0.78rem;
    color: #b3b3b3;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.35rem;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: #1DB954;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.4rem;
}
.section-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 1.2rem;
}

/* ── Recommendation card ── */
.rec-card {
    background: linear-gradient(135deg, #181818 0%, #1e1e1e 100%);
    border: 1px solid #282828;
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    transition: all 0.25s ease;
    cursor: default;
}
.rec-card:hover {
    border-color: #1DB954;
    background: linear-gradient(135deg, #1e1e1e 0%, #242424 100%);
    transform: translateX(4px);
    box-shadow: 0 4px 20px rgba(29,185,84,0.12);
}
.rec-rank {
    font-size: 0.8rem;
    font-weight: 700;
    color: #535353;
    width: 24px;
    text-align: center;
    flex-shrink: 0;
}
.rec-icon {
    font-size: 1.8rem;
    width: 46px;
    height: 46px;
    background: linear-gradient(135deg, #1DB954, #158f3d);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.rec-info { flex: 1; min-width: 0; }
.rec-song {
    font-size: 0.97rem;
    font-weight: 600;
    color: #ffffff;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.rec-artist {
    font-size: 0.82rem;
    color: #b3b3b3;
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.rec-similarity {
    flex-shrink: 0;
    text-align: right;
}
.sim-badge {
    display: inline-block;
    background: rgba(29,185,84,0.15);
    color: #1DB954;
    border: 1px solid rgba(29,185,84,0.3);
    border-radius: 20px;
    padding: 0.2rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 600;
}

/* ── Popular song card ── */
.pop-card {
    background: #181818;
    border: 1px solid #282828;
    border-radius: 12px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
    transition: all 0.2s;
}
.pop-card:hover { border-color: #535353; background: #1e1e1e; }
.pop-rank-num {
    font-size: 1rem;
    font-weight: 700;
    color: #535353;
    width: 20px;
    text-align: center;
}
.pop-info { flex: 1; min-width: 0; }
.pop-song { font-size: 0.88rem; font-weight: 600; color: #e8e8e8; }
.pop-artist { font-size: 0.77rem; color: #b3b3b3; margin-top: 1px; }
.pop-score {
    font-size: 0.75rem;
    color: #1DB954;
    font-weight: 600;
}

/* ── Trending song card (distinct accent from popular) ── */
.trend-card {
    background: #181818;
    border: 1px solid #282828;
    border-radius: 12px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
    transition: all 0.2s;
}
.trend-card:hover { border-color: #ff6b6b; background: #1e1e1e; }
.trend-rank-num {
    font-size: 1rem;
    font-weight: 700;
    color: #535353;
    width: 20px;
    text-align: center;
}
.trend-info { flex: 1; min-width: 0; }
.trend-song { font-size: 0.88rem; font-weight: 600; color: #e8e8e8; }
.trend-artist { font-size: 0.77rem; color: #b3b3b3; margin-top: 1px; }
.trend-score {
    font-size: 0.75rem;
    color: #ff6b6b;
    font-weight: 600;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 3rem 2rem;
    color: #535353;
}
.empty-state .empty-icon { font-size: 3.5rem; margin-bottom: 1rem; }
.empty-state p { font-size: 0.95rem; }

/* ── Custom selectbox & slider styling ── */
[data-testid="stSelectbox"] > div > div {
    background: #181818 !important;
    border: 1px solid #282828 !important;
    border-radius: 10px !important;
    color: #e8e8e8 !important;
}
[data-testid="stSlider"] .stSlider > div > div > div {
    background: #1DB954 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1DB954 0%, #158f3d 100%) !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.7rem 2.5rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: scale(1.02) !important;
    box-shadow: 0 8px 24px rgba(29,185,84,0.35) !important;
}

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: transparent;
}
[data-baseweb="tab"] {
    background: #181818;
    border-radius: 8px 8px 0 0;
    color: #b3b3b3;
    font-weight: 600;
    padding: 0.5rem 1.2rem;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: #1e1e1e;
    color: #1DB954;
    border-bottom: 2px solid #1DB954;
}

/* ── Divider ── */
.green-divider {
    height: 2px;
    background: linear-gradient(90deg, #1DB954, transparent);
    border: none;
    margin: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_data():
    """Load pickled model artifacts with caching."""
    try:
        music_df  = pickle.load(open("music_df.pkl",  "rb"))
        similarity = pickle.load(open("similarity.pkl", "rb"))
        return music_df, similarity, None
    except FileNotFoundError as e:
        return None, None, str(e)


# ─── Recommendation Logic ──────────────────────────────────────────────────────
def recommend_songs(song_name: str, music_df, similarity, n: int = 10):
    """Return a DataFrame of n recommended songs for song_name."""
    matches = music_df[
        music_df["track_name"].str.lower() == song_name.lower()
    ]
    if matches.empty:
        return None

    song_index = matches.index[0]
    scores = sorted(
        enumerate(similarity[song_index]),
        key=lambda x: x[1],
        reverse=True,
    )

    recs, seen = [], set()
    for idx, score in scores:
        if idx == song_index:
            continue
        track  = music_df.iloc[idx]["track_name"]
        artist = music_df.iloc[idx]["artists"]
        key    = (track, artist)
        if key not in seen:
            seen.add(key)
            recs.append({"Song": track, "Artist": artist, "Similarity": round(score, 3)})
        if len(recs) == n:
            break

    return pd.DataFrame(recs) if recs else None


def get_top_popular(music_df, n: int = 10):
    """Return the top-n most popular songs."""
    return (
        music_df[["track_name", "artists", "popularity"]]
        .drop_duplicates(subset=["track_name", "artists"])
        .sort_values("popularity", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def get_trending(music_df, n: int = 10):
    """
    Return the top-n 'trending' songs — ranked by a composite hype score
    of energy + danceability + valence, distinct from raw popularity.
    Surfaces upbeat, high-energy tracks that feel current even if they
    aren't the most historically popular.
    """
    trending_df = music_df.drop_duplicates(subset=["track_name", "artists"]).copy()
    trending_df["hype_score"] = (
        trending_df["energy"] * 0.4
        + trending_df["danceability"] * 0.35
        + trending_df["valence"] * 0.25
    )
    return (
        trending_df[["track_name", "artists", "hype_score"]]
        .sort_values("hype_score", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ─── Layout ───────────────────────────────────────────────────────────────────
def render_sidebar(music_df):
    with st.sidebar:
        st.markdown("## 🎵 Song Recommender")
        st.markdown("---")
        st.markdown("""
**How it works**

1. Select a song from the dropdown  
2. Adjust how many recommendations you want  
3. Hit **Recommend Songs**

The engine uses **cosine similarity** on 10 audio features — danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo and popularity — to surface the closest musical neighbours.
        """)
        st.markdown("---")
        if music_df is not None:
            st.markdown("### 📊 Dataset")
            total_songs   = music_df["track_name"].nunique()
            total_artists = music_df["artists"].nunique()
            st.metric("Songs",   f"{total_songs:,}")
            st.metric("Artists", f"{total_artists:,}")
        st.markdown("---")
        st.markdown("### 🔗 Links")
        st.markdown("""
- [Spotify](https://spotify.com)  
- [Kaggle Dataset](https://www.kaggle.com)  
- [Source Code](https://github.com)
        """)
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.caption("Built with ❤️ using Streamlit")


def render_stat_cards(music_df):
    total_songs   = music_df["track_name"].nunique()
    total_artists = music_df["artists"].nunique()
    avg_pop       = round(music_df["popularity"].mean(), 1)
    avg_dance     = round(music_df["danceability"].mean(), 2)

    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-value">{total_songs:,}</div>
            <div class="stat-label">Total Songs</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{total_artists:,}</div>
            <div class="stat-label">Artists</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{avg_pop}</div>
            <div class="stat-label">Avg Popularity</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{avg_dance}</div>
            <div class="stat-label">Avg Danceability</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_recommendation_card(rank: int, row):
    icons = ["🎵","🎶","🎸","🎹","🎺","🎻","🥁","🎷","🎙","🎤"]
    icon  = icons[(rank - 1) % len(icons)]
    sim_pct = int(row["Similarity"] * 100)

    st.markdown(f"""
    <div class="rec-card">
        <div class="rec-rank">#{rank}</div>
        <div class="rec-icon">{icon}</div>
        <div class="rec-info">
            <div class="rec-song">{row["Song"]}</div>
            <div class="rec-artist">👤 {row["Artist"]}</div>
        </div>
        <div class="rec-similarity">
            <div class="sim-badge">⭐ {sim_pct}%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_popular_card(rank: int, row):
    st.markdown(f"""
    <div class="pop-card">
        <div class="pop-rank-num">{rank}</div>
        <div class="pop-info">
            <div class="pop-song">{row["track_name"]}</div>
            <div class="pop-artist">{row["artists"]}</div>
        </div>
        <div class="pop-score">🔥 {int(row["popularity"])}</div>
    </div>
    """, unsafe_allow_html=True)


def render_trending_card(rank: int, row):
    hype_pct = int(row["hype_score"] * 100)
    st.markdown(f"""
    <div class="trend-card">
        <div class="trend-rank-num">{rank}</div>
        <div class="trend-info">
            <div class="trend-song">{row["track_name"]}</div>
            <div class="trend-artist">{row["artists"]}</div>
        </div>
        <div class="trend-score">📈 {hype_pct}%</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Load data
    with st.spinner("Loading music data…"):
        music_df, similarity, error = load_data()

    if error:
        st.error(f"❌ Could not load model files: `{error}`")
        st.info("Make sure `music_df.pkl` and `similarity.pkl` are in the same directory as `app.py`.")
        st.stop()

    render_sidebar(music_df)

    # Hero
    st.markdown("""
    <div class="hero-header">
        <h1>🎵 Song Recommender</h1>
        <p>Discover songs that sound just like the ones you love — powered by audio feature similarity</p>
    </div>
    """, unsafe_allow_html=True)

    render_stat_cards(music_df)
    st.markdown('<hr class="green-divider">', unsafe_allow_html=True)

    # ── Two-column layout ──────────────────────────────────────────────────────
    left, right = st.columns([1.3, 1], gap="large")

    with left:
        # Search & controls
        st.markdown('<div class="section-label">Discover</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Find Similar Songs</div>', unsafe_allow_html=True)

        song_list = sorted(music_df["track_name"].dropna().unique().tolist())

        # Artist filter
        artist_list = ["All Artists"] + sorted(music_df["artists"].dropna().unique().tolist())
        selected_artist = st.selectbox("🎤 Filter by Artist (optional)", artist_list)

        if selected_artist != "All Artists":
            filtered_songs = music_df[music_df["artists"] == selected_artist]["track_name"].dropna().unique().tolist()
            filtered_songs = sorted(filtered_songs)
        else:
            filtered_songs = song_list

        selected_song = st.selectbox(
            "🔍 Search for a song",
            filtered_songs,
            help="Type to search across the entire catalogue",
        )

        n_recs = st.slider(
            "Number of recommendations",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
        )

        recommend_clicked = st.button("🎵 Recommend Songs", use_container_width=True)

        # ── Recommendation results ─────────────────────────────────────────────
        if recommend_clicked:
            if not selected_song:
                st.warning("Please select a song first.")
            else:
                with st.spinner("Finding your perfect matches…"):
                    time.sleep(0.4)   # brief pause for UX feel
                    results = recommend_songs(selected_song, music_df, similarity, n=n_recs)

                if results is None:
                    st.error(f'No recommendations found for "{selected_song}".')
                else:
                    st.markdown('<hr class="green-divider">', unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="section-label">Results</div>'
                        f'<div class="section-title">Songs like <em>"{selected_song}"</em></div>',
                        unsafe_allow_html=True,
                    )
                    for i, row in results.iterrows():
                        render_recommendation_card(i + 1, row)

                    # Download button
                    csv = results.to_csv(index=False)
                    st.download_button(
                        "⬇️  Export recommendations as CSV",
                        data=csv,
                        file_name=f"recommendations_{selected_song[:20].replace(' ','_')}.csv",
                        mime="text/csv",
                    )
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">🎧</div>
                <p>Select a song and click <strong>Recommend Songs</strong><br>to discover your next favourite track</p>
            </div>
            """, unsafe_allow_html=True)

    with right:
        # Popular & Trending songs (tabbed)
        st.markdown('<div class="section-label">Charts</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Discover the Charts</div>', unsafe_allow_html=True)

        tab_popular, tab_trending = st.tabs(["🔥 Top Popular", "📈 Trending Now"])

        with tab_popular:
            st.caption("Ranked by raw popularity score")
            top_songs = get_top_popular(music_df, n=15)
            for i, row in top_songs.iterrows():
                render_popular_card(i + 1, row)

        with tab_trending:
            st.caption("Ranked by energy + danceability + valence — the upbeat, current-feeling tracks")
            trending_songs = get_trending(music_df, n=15)
            for i, row in trending_songs.iterrows():
                render_trending_card(i + 1, row)


if __name__ == "__main__":
    main()
