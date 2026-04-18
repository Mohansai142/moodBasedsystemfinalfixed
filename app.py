import os
import sys
# ── Permanent fix: forces protobuf to use pure-Python mode ──────────────────
# Prevents "TypeError: Descriptors cannot be created directly" from TensorFlow
# regardless of which protobuf version is installed on the machine.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# ── Permanent fix: force UTF-8 output so emoji/unicode prints on Windows ────
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
# ────────────────────────────────────────────────────────────────────────────

from flask import Flask, render_template, Response, jsonify, url_for, request, redirect
from core.camera import VideoCamera, get_final_emotion_index, emotion_dict, last_emotion_text, last_intent
from core.text_builder import build_bert_input
from core.intent_classifier import predict_intent

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Spotify - Proper integration
try:
    import spotipy
    from spotipy.oauth2 import SpotifyClientCredentials
    SPOTIFY_AVAILABLE = True
    print("[OK] Spotify imported successfully")
except ImportError as e:
    print(f"[WARN] Spotify import error: {e}")
    print("Continuing without Spotify integration...")
    spotipy = None
    SpotifyClientCredentials = None
    SPOTIFY_AVAILABLE = False

import pandas as pd
import requests
import sys
import random
import os
from dotenv import load_dotenv

load_dotenv()

# Initialize Spotify if available
if SPOTIFY_AVAILABLE:
    try:
        # Create OAuth manager with token caching
        auth_manager = spotipy.SpotifyOAuth(
            client_id=os.getenv("SPOTIFY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
            redirect_uri="http://127.0.0.1:5000/callback",
            scope="user-read-private user-read-email playlist-read-private",
            cache_path=".spotify_cache"  # Add token caching
        )
        
        # Create Spotify client with retries and timeout
        sp = spotipy.Spotify(
            auth_manager=auth_manager,
            requests_timeout=15,
            retries=3
        )
        print("✅ Spotify OAuth initialized successfully")
    except Exception as e:
        print(f"⚠️ Spotify OAuth initialization error: {e}")
        print("Continuing without Spotify integration...")
        sp = None
        SPOTIFY_AVAILABLE = False
else:
    sp = None

app = Flask(__name__)

# ================= YOUTUBE SETUP =================
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

# ================= API NINJAS SETUP =================
API_NINJAS_KEY = os.getenv("API_NINJAS_KEY")

# Emotion → Quote Category Mapping
EMOTION_TO_QUOTE_CATEGORY = {
    "Happy": "happiness",
    "Sad": "hope",
    "Angry": "calm",
    "Fear": "courage",
    "Surprise": "wonder",
    "Disgust": "acceptance",
    "Neutral": "balance"
}

# Emotion → Intent Mapping for Mudras
MUDRAS_EMOTION_TO_INTENT = {
    "Happy": "uplifting",
    "Sad": "sad_comfort",   # Sad → comforting mudras to reduce sadness
    "Angry": "calm",
    "Fear": "focus",
    "Surprise": "energetic",
    "Disgust": "calm",
    "Neutral": "calm"
}

# Emotion → Intent Mapping for Music (matches Spotify playlists)
EMOTION_TO_INTENT = {
    "Happy": "uplifting",
    "Sad": "sad_comfort",
    "Neutral": "calm",
    "Angry": "calm",
    "Fear": "calm",
    "Surprise": "energetic",
    "Disgust": "calm"
}

def get_youtube_videos(intent, max_results=5):

    intent_keywords = {
        "calm": "calming meditation relaxing music",
        "focus": "deep focus study music concentration",
        "energetic": "energetic workout motivation music",
        "uplifting": "motivational inspirational uplifting videos",
        "sad_comfort": "comforting emotional support videos"
    }

    query = intent_keywords.get(intent, "motivational videos")

    try:
        response = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "type": "video",
                "maxResults": max_results,
                "q": query,
                "key": YOUTUBE_API_KEY
            }
        )

        if response.status_code == 200:
            data = response.json()
            videos = []

            for item in data.get("items", []):
                video_id = item.get("id", {}).get("videoId")
                title = item.get("snippet", {}).get("title", "")

                if video_id:
                    videos.append({
                        "title": title,
                        "embed_link": f"https://www.youtube.com/embed/{video_id}"
                    })

            return videos
        else:
            print("YouTube API error:", response.status_code)
            return []

    except Exception as e:
        print("YouTube error:", e)
        return []


def get_quotes_from_api_ninjas(emotion, count=10):
    """Get multiple quotes from API Ninjas based on emotion"""
    
    quotes = []
    
    try:
        # Send request to API Ninjas general quotes endpoint (category is premium only)
        response = requests.get(
            "https://api.api-ninjas.com/v1/quotes",
            headers={
                "X-Api-Key": API_NINJAS_KEY
            },
            params={
                # Remove category parameter since it's premium only
                # Use general quotes instead
            },
            timeout=10
        )
        
        print(f"API Ninjas Response Status: {response.status_code}")
        print(f"API Ninjas Response Headers: {response.headers}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"API Ninjas Response Data: {data}")
            
            if data and len(data) > 0:
                # Get up to count quotes from response
                for i, quote_data in enumerate(data[:count]):
                    quotes.append({
                        "quote": quote_data.get("quote", ""),
                        "author": quote_data.get("author", "Unknown"),
                        "category": EMOTION_TO_QUOTE_CATEGORY.get(emotion, "inspirational")
                    })
                print(f"Successfully fetched {len(quotes)} quotes from API Ninjas")
                return quotes
            else:
                print("API Ninjas returned empty data")
        
        # Log specific error details
        print(f"API Ninjas Error - Status: {response.status_code}")
        print(f"API Ninjas Error - Response: {response.text}")
        
    except requests.exceptions.RequestException as e:
        print(f"API Ninjas Request Exception: {e}")
    except Exception as e:
        print(f"API Ninjas General Error: {e}")
    
    # If we got some quotes, return them
    if quotes:
        return quotes
    
    # If API fails, return fallback quotes
    print("Using fallback quotes due to API failure")
    return [
        {"quote": "Growth begins when comfort ends.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Every day is a new beginning.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Believe in yourself and all that you are.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Challenges are what make life interesting.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Success is a journey, not a destination.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Your potential is endless.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Dream big and dare to fail.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "Be yourself; everyone else is taken.", "author": "Emotion Wellness", "category": "fallback"},
        {"quote": "The best time to plant a tree was 20 years ago.", "author": "Emotion Wellness", "category": "fallback"}
    ]


# ================= SPOTIFY PLAYLIST MAP =================
INTENT_PLAYLISTS = {
    "calm": "0ivu0dLBFXl0UMv4i6W0sd",
    "focus": "1q79vGpsg5SWwJ3VRVtBAb",
    "energetic": "4jW37umAGFKr2oQRAk5pAe",
    "uplifting": "4jW37umAGFKr2oQRAk5pAe",
    "sad_comfort": "0u4VpvCZUw4fJfbTYdL6XP"
}

def get_songs_from_intent(intent, limit=5):
    print("Intent:", intent)

    # ================================
    # 🔥 USER'S CUSTOM HARDCODED PLAYLISTS
    # ================================
    custom_data = {
        "calm": [
            {"Name": "Suzume", "Album": "Suzume Motion Picture", "Artist": "RADWIMPS", "URL": "1n1y2kFPISpF9WGD3JaFo5"},
            {"Name": "blue", "Album": "blue single", "Artist": "kamal.", "URL": "3be9ACTxtcL6Zm4vJRUiPG"},
            {"Name": "Calm Down (with Selena Gomez)", "Album": "Rave & Roses", "Artist": "Rema, Selena Gomez", "URL": "0WtM2NBVQNNJLh6scP13H8"},
            {"Name": "Aashiyan", "Album": "Barfi! Soundtrack", "Artist": "Pritam, Shreya Ghoshal", "URL": "7ttlemwytO21npSmLKqTBg"},
            {"Name": "Relaxing Ambience", "Album": "Nature Sounds", "Artist": "Nature", "URL": "3ZVpY8O9fK5E6FzKOHWcqJ"},
            {"Name": "Chhukar Mere Man Ko", "Album": "Unwind", "Artist": "Instrumental", "URL": "2w4wjkhy7jwhxpM90xKjHK"},
            {"Name": "Kya Yahi Pyar Hai", "Album": "Unwind", "Artist": "Instrumental", "URL": "1yfq5OUZos0DCKIqHu6jsM"},
            {"Name": "Pal Pal Dil Ke Paas", "Album": "Unwind", "Artist": "Instrumental", "URL": "1Dt1SdjNS7NBuQLB5cVW1o"},
            {"Name": "Tu Hi Re", "Album": "Unwind", "Artist": "Instrumental", "URL": "0XwdqABMfpAV8LTsSxNeBL"},
            {"Name": "Weightless", "Album": "Relaxation", "Artist": "Marconi Union", "URL": "1ZY1PqizIl78geGM4xWlEA"}
        ],
        "focus": [
            {"Name": "3 Hour Study Focus Music", "Album": "Focus", "Artist": "Various", "URL": "7xIPsXmUBhtcv8Txt3X1r2"},
            {"Name": "Concentration Music", "Album": "Focus", "Artist": "Various", "URL": "4vrOP2x70n3AjixczMujRw"},
            {"Name": "Bright Minds", "Album": "Focus", "Artist": "Various", "URL": "5AdMf3aHX31aIoT42WTaau"},
            {"Name": "Opening Your Brains", "Album": "Focus", "Artist": "Various", "URL": "754KDZEcBlOgyGjdvLPvsi"},
            {"Name": "Alpha Waves 8 - 14 Hz", "Album": "Focus", "Artist": "Various", "URL": "3uwWU07aFACdb9KeWTbiPL"},
            {"Name": "Experience", "Album": "Focus", "Artist": "Ludovico Einaudi", "URL": "0XUfyU2QviPAs6bxSpXYG4"},
            {"Name": "Time", "Album": "Inception", "Artist": "Hans Zimmer", "URL": "3z8h0TU7ReDPLIbEnYhWZb"},
            {"Name": "Interstellar", "Album": "Soundtrack", "Artist": "Hans Zimmer", "URL": "30m5x3of66B72P6aWeuB3f"},
            {"Name": "Focused", "Album": "Instrumental", "Artist": "Various", "URL": "4gwTtBlR6HaxwzgAuJqNdq"},
            {"Name": "Productivity", "Album": "Coding", "Artist": "Various", "URL": "7icGTyXLqkpxOsm4bfKn7s"}
        ],
        "energetic": [
            {"Name": "Kalaavathi", "Album": "Sarkaru Vaari Paata", "Artist": "Sid Sriram", "URL": "0hNPo5brQ2MLlrdVKZfHK9"},
            {"Name": "Baguntundhi Nuvvu Navvithe", "Album": "Telugu Happy", "Artist": "Sid Sriram", "URL": "1eWooUUh7E796VP86o15BN"},
            {"Name": "Pataas Pilla", "Album": "Telugu", "Artist": "Anirudh", "URL": "2dviQPe3xUZeAhURHzMDXf"},
            {"Name": "Puttene Prema", "Album": "Telugu Happy", "Artist": "Various", "URL": "2JAsg6txhUsMgRaKbLkCmm"},
            {"Name": "Undipova - Telugu", "Album": "Telugu Happy", "Artist": "Various", "URL": "2j8cgzNl4MzhTWHfobOJDO"},
            {"Name": "Romeo Juliet", "Album": "Telugu Happy", "Artist": "Various", "URL": "74PLxHWwuyBKjZ3vB7y6wS"},
            {"Name": "Naa Kanulu Yepudu", "Album": "Telugu Happy", "Artist": "Various", "URL": "3g6RB0ryX4qO3zNLNdpDPJ"},
            {"Name": "So So Ga", "Album": "Telugu Happy", "Artist": "Various", "URL": "43J2crZ8lW1HtoInqVvoGH"},
            {"Name": "Samajavaragamana", "Album": "Telugu Happy", "Artist": "Various", "URL": "3j9DrRebdWK1jkpOw9FZUy"},
            {"Name": "Chitti", "Album": "Jathi Ratnalu", "Artist": "Various", "URL": "6Z40IRipd6pNcUULY6SXng"}
        ],
        "uplifting": [
            {"Name": "Kalaavathi", "Album": "Sarkaru Vaari Paata", "Artist": "Sid Sriram", "URL": "0hNPo5brQ2MLlrdVKZfHK9"},
            {"Name": "Baguntundhi Nuvvu Navvithe", "Album": "Telugu Happy", "Artist": "Sid Sriram", "URL": "1eWooUUh7E796VP86o15BN"},
            {"Name": "Pataas Pilla", "Album": "Telugu", "Artist": "Anirudh", "URL": "2dviQPe3xUZeAhURHzMDXf"},
            {"Name": "Puttene Prema", "Album": "Telugu Happy", "Artist": "Various", "URL": "2JAsg6txhUsMgRaKbLkCmm"},
            {"Name": "Undipova - Telugu", "Album": "Telugu Happy", "Artist": "Various", "URL": "2j8cgzNl4MzhTWHfobOJDO"},
            {"Name": "Romeo Juliet", "Album": "Telugu Happy", "Artist": "Various", "URL": "74PLxHWwuyBKjZ3vB7y6wS"},
            {"Name": "Naa Kanulu Yepudu", "Album": "Telugu Happy", "Artist": "Various", "URL": "3g6RB0ryX4qO3zNLNdpDPJ"},
            {"Name": "So So Ga", "Album": "Telugu Happy", "Artist": "Various", "URL": "43J2crZ8lW1HtoInqVvoGH"},
            {"Name": "Samajavaragamana", "Album": "Telugu Happy", "Artist": "Various", "URL": "3j9DrRebdWK1jkpOw9FZUy"},
            {"Name": "Chitti", "Album": "Jathi Ratnalu", "Artist": "Various", "URL": "6Z40IRipd6pNcUULY6SXng"}
        ],
        "sad_comfort": [
            {"Name": "Diwali Deepaanni", "Album": "Item Songs", "Artist": "Various", "URL": "5E68CmEBJp76VtnhpHndjK"},
            {"Name": "Jarra Jarra", "Album": "Valmiki", "Artist": "Various", "URL": "1wVHlN2inEmT6f38MunqFi"},
            {"Name": "Jigelu Rani", "Album": "Rangasthalam", "Artist": "Various", "URL": "6GDclaTy1Bxr0hHpToPrt8"},
            {"Name": "Sakkubaai", "Album": "Item Songs", "Artist": "Various", "URL": "74hKstEIQ5JHMMpuDro8tK"},
            {"Name": "Veyira Cheyyi Veyira", "Album": "Item Songs", "Artist": "Various", "URL": "28BfTlO4dOrJANnNWCJjJy"},
            {"Name": "Poovai Poovai", "Album": "Item Songs", "Artist": "Various", "URL": "0l3eBsAGGnlnZ1ayHmp88C"},
            {"Name": "Ratthaalu", "Album": "Khaidi No 150", "Artist": "Various", "URL": "3rNghvkV7cw81THI5AwuqV"},
            {"Name": "Ippatikinka", "Album": "Item Songs", "Artist": "Various", "URL": "7eZnY5xCXHBhY7CqMW0pqt"},
            {"Name": "Kevvu Keka", "Album": "Item Songs", "Artist": "Various", "URL": "0UHrw6OXHLyoq0BjNS6lz3"},
            {"Name": "Swing Zara", "Album": "Jai Lava Kusa", "Artist": "Various", "URL": "1SJOGijQV7cRrfLstfZHzE"}
        ]
    }
    
    if intent in custom_data:
        print(f"✅ Using explicitly defined songs from {intent} playlist (Bypassed Spotify API restrictions)")
        import random
        # Select 'limit' amount of random unique songs from the intent's list
        playlist_tracks = custom_data[intent]
        randomized_tracks = random.sample(playlist_tracks, min(limit, len(playlist_tracks)))
        return pd.DataFrame(randomized_tracks)
    

    if not sp:
        print("⚠️ Spotify not available, returning fallback songs")
        fallback_data = [
            {"Name": "Beautiful Day", "Album": "Fallback Songs", "Artist": "Emotion Wellness", "URL": "4iV5W9uYEdYUVa79Axb7Rh"},
            {"Name": "Stay Positive", "Album": "Fallback Songs", "Artist": "Emotion Wellness", "URL": "4iV5W9uYEdYUVa79Axb7Rh"},
            {"Name": "Keep Moving Forward", "Album": "Fallback Songs", "Artist": "Emotion Wellness", "URL": "4iV5W9uYEdYUVa79Axb7Rh"}
        ]
        return pd.DataFrame(fallback_data)

    # ================================
    # 🔥 TRY 1: PLAYLIST API (OAuth)
    # ================================
    try:
        print("➡️ Trying playlist API with OAuth...")
        playlist_id = INTENT_PLAYLISTS.get(intent)
        
        if not playlist_id:
            print("❌ No playlist found for intent")
            raise ValueError("No playlist found")
        
        print(f"📋 Playlist ID: {playlist_id}")
        print("🔐 Fetching songs using OAuth authentication...")
        results = sp.playlist_items(playlist_id, limit=limit)

        tracks = []
        for item in results["items"]:
            track = item.get("track")
            if not track or not track.get("id"):
                continue

            tracks.append({
                "Name": track["name"],
                "Album": track["album"]["name"],
                "Artist": track["artists"][0]["name"],
                "URL": track["id"]
            })

        if len(tracks) > 0:
            print(f"✅ Playlist SUCCESS with OAuth ({len(tracks)} songs)")
            return pd.DataFrame(tracks)
        else:
            print("❌ Playlist returned no songs")
            raise ValueError("No songs in playlist")

    except Exception as e:
        print(f"❌ Playlist FAILED with OAuth: {e}")
        # Check if it's a 403 or timeout error
        if "403" in str(e) or "premium" in str(e).lower():
            print("❌ 403/Premium error → switching to search")
        elif "timeout" in str(e).lower() or "readtimeout" in str(e).lower():
            print("Playlist timeout → switching to search")
        else:
            print("Playlist error → switching to search")

    # ================================
    # 🔥 TRY 2: SEARCH API (OAuth)
    # ================================
    try:
        print("➡️ Trying search API with OAuth...")
        
        # Use simple search queries
        search_queries = {
            "calm": "calm relaxing music",
            "focus": "focus study music",
            "energetic": "energetic workout music",
            "uplifting": "uplifting happy music",
            "sad_comfort": "sad emotional music"
        }
        
        query = search_queries.get(intent, "music")
        print(f"🔍 Search query: {query}")
        print("🔐 Searching using OAuth authentication...")
        
        results = sp.search(q=query, type="track", limit=limit)

        tracks = []
        for item in results["tracks"]["items"]:
            if not item or not item.get("id"):
                continue

            tracks.append({
                "Name": item["name"],
                "Album": item["album"]["name"],
                "Artist": item["artists"][0]["name"],
                "URL": item["id"]
            })

        if len(tracks) > 0:
            print(f"✅ Search SUCCESS with OAuth ({len(tracks)} songs)")
            return pd.DataFrame(tracks)
        else:
            print("❌ Search returned no songs")
            raise ValueError("No songs found in search")

    except Exception as e:
        print(f"❌ Search FAILED with OAuth: {e}")
        if "403" in str(e) or "premium" in str(e).lower():
            print("❌ 403/Premium error → using fallback data")
        elif "timeout" in str(e).lower() or "readtimeout" in str(e).lower():
            print("Search timeout → using fallback data")
        else:
            print("Search error → using fallback data")

    # ================================
    # 🔥 FINAL FALLBACK (INTENT BASED)
    # ================================
    print("⚠️ Using fallback data")
    
    fallback_data = {
        "calm": [
            {"Name": "Weightless", "Album": "Relaxation", "Artist": "Marconi Union", "URL": "1ZY1PqizIl78geGM4xWlEA"},
            {"Name": "Bloom", "Album": "Ambient", "Artist": "ODESZA", "URL": "5sRaVb2GZ0g0nZl6n3oXfA"}
        ],
        "focus": [
            {"Name": "Experience", "Album": "Focus", "Artist": "Ludovico Einaudi", "URL": "0XUfyU2QviPAs6bxSpXYG4"},
            {"Name": "Time", "Album": "Inception", "Artist": "Hans Zimmer", "URL": "3z8h0TU7ReDPLIbEnYhWZb"}
        ],
        "energetic": [
            {"Name": "Believer", "Album": "Evolve", "Artist": "Imagine Dragons", "URL": "0pqnGHJpmpxLKifKRmU6WP"},
            {"Name": "Stronger", "Album": "Graduation", "Artist": "Kanye West", "URL": "3DK6m7It6Pw857FcQftMds"}
        ],
        "uplifting": [
            {"Name": "On Top of the World", "Album": "Night Visions", "Artist": "Imagine Dragons", "URL": "6QgjcU0zLnzq5OrUoSZ3OK"},
            {"Name": "Happy", "Album": "Girl", "Artist": "Pharrell Williams", "URL": "60nZcImufyMA1MKQY3dcCH"}
        ],
        "sad_comfort": [
            {"Name": "Fix You", "Album": "X&Y", "Artist": "Coldplay", "URL": "7LVHVU3tWfcxj5aiPFEW4Q"},
            {"Name": "Let Her Go", "Album": "All the Little Lights", "Artist": "Passenger", "URL": "2jyj7z0H1o1s8aVtF5vR9L"}
        ]
    }

    return pd.DataFrame(fallback_data.get(intent, fallback_data["calm"]))


# ================= GLOBAL STATE =================
is_detecting = False
current_camera = None


# ================= ROUTES =================

@app.route('/callback')
def callback():
    """Handle Spotify OAuth callback and redirect back to music"""
    try:
        # Get authorization code from the callback
        code = request.args.get('code')
        if code:
            print("✅ OAuth authorization code received")
            
            # Exchange code for token and cache it
            token_info = sp.auth_manager.get_access_token(code)
            if token_info:
                print("✅ OAuth token exchanged and cached successfully")
                
                # Get emotion and intent from state parameter or query params
                state = request.args.get('state', '')
                emotion = request.args.get('emotion')
                intent = request.args.get('intent')
                
                # Parse state if it contains emotion/intent
                if state and '=' in state:
                    params = dict(param.split('=') for param in state.split('&') if '=' in param)
                    emotion = emotion or params.get('emotion')
                    intent = intent or params.get('intent')
                
                print(f"🔗 Redirecting back to songs - Emotion: {emotion}, Intent: {intent}")
                
                # Redirect back to songs page with parameters
                if intent:
                    return redirect(url_for('songs_recommendations', emotion=emotion, intent=intent))
                else:
                    return redirect(url_for('menu'))
            else:
                print("❌ Failed to exchange token")
                return redirect(url_for('menu'))
        else:
            print("❌ No authorization code received")
            return redirect(url_for('menu'))
    except Exception as e:
        print(f"❌ Callback error: {e}")
        return redirect(url_for('menu'))


@app.route('/login')
def login():
    """Redirect user to Spotify for authentication with state preservation"""
    try:
        if not SPOTIFY_AVAILABLE:
            return "Spotify not available"
        
        # Get emotion and intent from query params
        emotion = request.args.get('emotion')
        intent = request.args.get('intent')
        
        # Create state parameter to preserve emotion/intent
        state = ""
        if emotion and intent:
            state = f"emotion={emotion}&intent={intent}"
        elif emotion:
            state = f"emotion={emotion}"
        elif intent:
            state = f"intent={intent}"
        
        print(f"🔗 Redirecting to Spotify for authentication - State: {state}")
        
        # Get the authorization URL with state
        auth_url = sp.auth_manager.get_authorize_url(state=state)
        return redirect(auth_url)
    except Exception as e:
        print(f"❌ Login error: {e}")
        return redirect(url_for('menu'))


@app.route('/')
def home():
    global is_detecting, current_camera
    is_detecting = False
    if current_camera:
        current_camera.stop()
        current_camera = None
    return render_template('home.html')


@app.route('/detector')
def detector():
    return render_template('detector.html')


@app.route('/detection_history')
def detection_history():
    # Sample detection history data (you can replace with database later)
    history_data = [
        {
            "date": "2024-02-17 14:30",
            "emotion": "Happy",
            "intent": "uplifting",
            "confidence": 0.92
        },
        {
            "date": "2024-02-17 10:15",
            "emotion": "Neutral", 
            "intent": "calm",
            "confidence": 0.85
        },
        {
            "date": "2024-02-16 18:45",
            "emotion": "Sad",
            "intent": "sad_comfort", 
            "confidence": 0.78
        }
    ]
    
    return render_template('detection_history.html', history=history_data)

@app.route('/menu')
def menu():
    # Use imported global variables from camera.py
    return render_template(
        'menu.html',
        emotion=last_emotion_text,
        intent=last_intent if last_intent else "calm"
    )


# ================= SONGS =================

@app.route('/recommendations/songs')
def songs_recommendations():
    print("🔥 SONGS ROUTE HIT")

    global last_emotion_text, last_intent

    emotion = last_emotion_text if last_emotion_text else "Neutral"
    intent = last_intent if last_intent else "calm"

    print("Emotion:", emotion)
    print("Intent:", intent)

    # Check if Spotify is available and authenticated
    if SPOTIFY_AVAILABLE and sp:
        try:
            # Check if we have a cached token first
            token_info = sp.auth_manager.get_cached_token()
            if token_info:
                print("✅ Found cached OAuth token - fetching songs")
                songs_df = get_songs_from_intent(intent)
            else:
                print("❌ No cached OAuth token - redirecting to login")
                return redirect(url_for('login', emotion=emotion, intent=intent))
        except Exception as e:
            print(f"❌ Token check error: {e}")
            print("🔄 Redirecting to Spotify login...")
            return redirect(url_for('login', emotion=emotion, intent=intent))
    else:
        print("⚠️ Spotify not available - using fallback")
        songs_df = get_songs_from_intent(intent)

    print("Songs count:", len(songs_df))

    return render_template(
        'songs.html',
        data=songs_df,
        emotion=emotion,
        intent=intent
    )


# ================= VIDEOS =================

@app.route('/recommendations/videos')
def videos_recommendations():
    global last_emotion_text, last_intent

    intent = last_intent if last_intent else "calm"

    videos = get_youtube_videos(intent, max_results=5)

    if videos:
        video_df = pd.DataFrame(videos)
    else:
        video_df = pd.DataFrame(columns=["title", "embed_link"])

    return render_template(
        'videos.html',
        data=video_df,
        emotion=last_emotion_text,
        intent=intent
    )


# ================= MUDRAS =================

@app.route('/recommendations/mudras')
def mudras_recommendations():
    # Get emotion from query param or use global
    emotion = request.args.get("emotion", last_emotion_text or "Neutral")
    
    # Convert emotion → intent using mudras-specific mapping
    intent = MUDRAS_EMOTION_TO_INTENT.get(emotion, "calm")
    
    # Load dataset from external JSON file
    try:
        import json
        with open('data/mudras.json', 'r', encoding='utf-8') as f:
            mudras_data = json.load(f)
    except FileNotFoundError:
        # Fallback to hardcoded dataset if file not found
        mudras_data = [
            {
                "name": "Gyan Mudra",
                "benefit": "Improves concentration and memory",
                "instruction": "Touch thumb and index finger together",
                "image": "https://via.placeholder.com/150",
                "intent": ["focus", "calm", "balance"]
            },
            {
                "name": "Prana Mudra",
                "benefit": "Boosts energy and vitality",
                "instruction": "Join ring finger and little finger with thumb",
                "image": "https://via.placeholder.com/150",
                "intent": ["energetic", "uplifting"]
            }
        ]
    
    # Filter dataset based on intent
    filtered_mudras = [
        mudra for mudra in mudras_data if intent in mudra["intent"]
    ]
    
    # Ensure we have some results (fallback to calm mudras)
    if not filtered_mudras:
        filtered_mudras = [
            mudra for mudra in mudras_data if "calm" in mudra["intent"]
        ]

    # Randomly pick exactly 5 mudras so they change with each visit / emotion change
    filtered_mudras = random.sample(filtered_mudras, min(5, len(filtered_mudras)))
    
    return render_template(
        "mudras.html",
        data=filtered_mudras,
        emotion=emotion,
        intent=intent
    )


# ================= QUOTES =================

@app.route('/recommendations/quotes')
def quotes_recommendations():
    # Read emotion from query parameter, default to "Neutral" if not provided
    emotion = request.args.get("emotion", "Neutral")
    
    # Get 10 quotes from API Ninjas
    quotes_data = get_quotes_from_api_ninjas(emotion, count=10)
    
    return render_template(
        'quotes.html',
        quotes=quotes_data,
        emotion=emotion
    )

@app.route('/api/quote')
def api_quote():
    # Accept emotion query param
    emotion = request.args.get("emotion", "Neutral")
    
    # Return JSON using API Ninjas (single quote for refresh)
    quote_data = get_quotes_from_api_ninjas(emotion, count=1)
    return jsonify(quote_data[0] if quote_data else {})


# ================= STOP DETECTION =================

@app.route('/stop_detection')
def stop_detection():
    global is_detecting, current_camera, last_emotion_text, last_intent

    is_detecting = False

    if current_camera:
        current_camera.stop()
        current_camera = None

    final_emotion_index = get_final_emotion_index()
    last_emotion_text = emotion_dict.get(final_emotion_index, "Neutral")

    user_text = request.args.get("user_text", "").strip()

    if user_text:
        bert_text = build_bert_input(last_emotion_text, user_text)
    else:
        bert_text = build_bert_input(last_emotion_text)

    last_intent, confidence = predict_intent(bert_text)

    print("Emotion:", last_emotion_text)
    print("Intent:", last_intent, "Confidence:", confidence)

    return jsonify({
        "emotion": last_emotion_text,
        "intent": last_intent,
        "redirect_url": url_for('menu')
    })


# ================= VIDEO STREAM =================

def gen(camera):
    global is_detecting
    while is_detecting and camera:
        frame, _ = camera.get_frame()
        if frame is None:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n\r\n'
        )


@app.route('/video_feed')
def video_feed():
    global is_detecting, current_camera

    if current_camera:
        current_camera.stop()

    current_camera = VideoCamera()
    is_detecting = True

    return Response(
        gen(current_camera),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
