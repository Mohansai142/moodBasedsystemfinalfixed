from spotipy import Spotify
from spotipy.oauth2 import SpotifyClientCredentials
import pandas as pd

import os
from dotenv import load_dotenv
load_dotenv()

# ✅ SPOTIFY AUTH (YOUR NEW KEYS)
auth_manager = SpotifyClientCredentials(
    client_id=os.getenv("SPOTIFY_CLIENT_ID"),
    client_secret=os.getenv("SPOTIFY_CLIENT_SECRET")
)
sp = Spotify(auth_manager=auth_manager)

# 🔑 INTENT → PLAYLIST MAP
INTENT_PLAYLISTS = {
    "calm": "3yT3sMeDhNHloaBjvHLLtk",
    "focus": "0u4VpvCZUw4fJfbTYdL6XP",
    "energetic": "4jW37umAGFKr2oQRAk5pAe",
    "uplifting": "4jW37umAGFKr2oQRAk5pAe",
    "sad_comfort": "0u4VpvCZUw4fJfbTYdL6XP"
}


def get_songs_from_intent(intent, limit=10):
    print("\n🎵 ===============================")
    print("🎵 INTENT RECEIVED:", intent)
    print("🎵 ===============================")

    playlist_id = INTENT_PLAYLISTS.get(intent)

    if not playlist_id:
        print("❌ No playlist found for intent")
        return pd.DataFrame(columns=["Name", "Album", "Artist", "URL"])

    # ================================
    # 🔥 TRY 1: PLAYLIST API
    # ================================
    try:
        print("➡️ Trying playlist API...")
        results = sp.playlist_items(playlist_id, limit=limit)

        tracks = []  # ✅ RESET

        for item in results.get("items", []):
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
            print(f"✅ Playlist SUCCESS ({len(tracks)} songs)")
            return pd.DataFrame(tracks)

    except Exception as e:
        print("❌ Playlist FAILED:", e)

    # ================================
    # 🔥 TRY 2: SEARCH API
    # ================================
    try:
        print("➡️ Trying search API...")
        results = sp.search(q=intent + " music", type="track", limit=limit)

        tracks = []  # ✅ RESET AGAIN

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
            print(f"✅ Search SUCCESS ({len(tracks)} songs)")
            return pd.DataFrame(tracks)

    except Exception as e:
        print("❌ Search FAILED:", e)

    # ================================
    # 🔥 FINAL FALLBACK (INTENT BASED)
    # ================================
    print("⚠️ Using FALLBACK DATA")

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