import os
import random
import subprocess
import time

import spotipy
from spotipy.oauth2 import SpotifyOAuth


def init_spotify() -> spotipy.Spotify:
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=os.environ["SPOTIFY_CLIENT_ID"],
            client_secret=os.environ["SPOTIFY_CLIENT_SECRET"],
            redirect_uri=os.environ["SPOTIFY_REDIRECT_URI"],
            scope=os.environ["SPOTIFY_SCOPE"],
            cache_path=".spotify_cache",
        )
    )


def get_tracks(sp: spotipy.Spotify, artist_name: str) -> list[dict]:
    """Return a list of {"uri": ..., "name": ...} dicts for the artist."""
    artist_results = sp.search(q=artist_name, type="artist")
    artists = artist_results["artists"]["items"]
    if not artists:
        print(f"Artist '{artist_name}' not found on Spotify.")
        return []

    artist = next(
        (a for a in artists if a["name"].lower() == artist_name.lower()),
        artists[0],
    )
    artist_id = artist["id"]
    print(f"Found artist: {artist['name']} (id: {artist_id})")

    seen = set()
    tracks = []
    for offset in range(0, 40, 10):
        results = sp.search(q=artist_name, type="track", offset=offset)
        items = results["tracks"]["items"]
        if not items:
            break
        for track in items:
            if any(a["id"] == artist_id for a in track["artists"]):
                if track["uri"] not in seen:
                    seen.add(track["uri"])
                    tracks.append({
                        "uri":        track["uri"],
                        "name":       track["name"],
                        "popularity": track.get("popularity", 0),
                    })

    # Sort by popularity so the most well-known songs are at the top
    tracks.sort(key=lambda t: t["popularity"], reverse=True)

    if tracks:
        print("  Top tracks by popularity:")
        for t in tracks[:5]:
            print(f"    {t['name']} (popularity: {t['popularity']})")

    return tracks


def _build_weights(tracks: list[dict]) -> list[float]:
    """Weight each track by its Spotify popularity score (0–100), floor at 1."""
    return [max(float(t.get("popularity", 1)), 1.0) for t in tracks]


def play_random_track(sp: spotipy.Spotify, tracks: list[dict], artist_name: str):
    if not tracks:
        print("No tracks found on Spotify.")
        return

    weights  = _build_weights(tracks)
    chosen   = random.choices(tracks, weights=weights, k=1)[0]

    subprocess.Popen(["open", "-a", "Spotify"])
    time.sleep(2)

    devices = sp.devices()["devices"]
    if not devices:
        print("No active Spotify device found — open Spotify and try again.")
        return

    sp.start_playback(device_id=devices[0]["id"], uris=[chosen["uri"]])
    print(f"Now playing: {chosen['name']} — {artist_name}")
    return chosen["name"]
