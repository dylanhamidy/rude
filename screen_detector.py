"""
Screen detector, monitors your screen for Hearts2Hearts member faces.
When a member's face is visible on screen, Spotify plays a random H2H song.

Run:
  python screen_detector.py

Grant Screen Recording permission when macOS prompts:
  System Settings → Privacy & Security → Screen Recording
"""

import os
import subprocess
import tempfile
import threading
import time

import cv2
import face_recognition
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from detector import best_match, load_member_encodings
from spotify_helper import get_tracks, init_spotify, play_random_track

load_dotenv()

MEMBERS_DIR          = os.getenv("MEMBERS_DIR", "members")
ARTIST_NAME          = os.getenv("ARTIST_NAME", "Hearts2Hearts")
DETECTION_COOLDOWN   = int(os.getenv("DETECTION_COOLDOWN", "10"))
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.5"))

_SCAN_INTERVAL   = 1.0   # seconds between screen grabs
_DETECTION_SCALE = 0.3   # shrink screen before running face detection

# Shared state updated by the detection thread, read by the display loop
_state_lock     = threading.Lock()
_current_member = None   # str or None
_current_emote  = None
_current_track  = None


def capture_screen() -> np.ndarray:
    """Capture the screen via macOS screencapture CLI — no native lib needed."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = f.name
    try:
        subprocess.run(
            ["screencapture", "-x", tmp],
            check=True, capture_output=True
        )
        return np.array(Image.open(tmp).convert("RGB"))
    finally:
        os.unlink(tmp)


def detection_loop(known_encodings, known_names, member_emotes, sp, tracks):
    global _current_member, _current_emote, _current_track
    last_triggered = 0
    spotify_lock   = threading.Lock()

    while True:
        try:
            rgb_full = capture_screen()
        except Exception as e:
            print(f"[Screen] Capture error: {e}")
            time.sleep(_SCAN_INTERVAL)
            continue

        small = cv2.resize(rgb_full, (0, 0), fx=_DETECTION_SCALE, fy=_DETECTION_SCALE)
        locs  = face_recognition.face_locations(small)
        encs  = face_recognition.face_encodings(small, locs)

        found_member = None
        found_emote  = None
        for enc in encs:
            member, _ = best_match(known_encodings, known_names, enc, FACE_MATCH_THRESHOLD)
            if member:
                found_member = member
                found_emote  = member_emotes[member]
                break

        with _state_lock:
            _current_member = found_member
            _current_emote  = found_emote

        if found_member:
            now = time.time()
            with spotify_lock:
                should_trigger = (now - last_triggered > DETECTION_COOLDOWN)
                if should_trigger:
                    last_triggered = now

            if should_trigger:
                print(f"[Screen] Detected: {found_member} {found_emote} — triggering Spotify...")

                def trigger():
                    global _current_track
                    track_name = play_random_track(sp, tracks, ARTIST_NAME)
                    if track_name:
                        with _state_lock:
                            _current_track = track_name

                threading.Thread(target=trigger, daemon=True).start()

        time.sleep(_SCAN_INTERVAL)


_TEXT_FONT  = "/System/Library/Fonts/Supplemental/Arial.ttf"
_EMOJI_FONT = "/System/Library/Fonts/Apple Color Emoji.ttc"


def make_status_frame(member, emote, track, width=420, height=120):
    """Render the status window using PIL — crisp text, no backgrounds."""
    img  = Image.new("RGB", (width, height), (15, 10, 26))
    draw = ImageDraw.Draw(img)

    try:
        font_title  = ImageFont.truetype(_TEXT_FONT, 14)
        font_status = ImageFont.truetype(_TEXT_FONT, 22)
        font_track  = ImageFont.truetype(_TEXT_FONT, 12)
        font_emoji  = ImageFont.truetype(_EMOJI_FONT, 22)
    except OSError:
        font_title = font_status = font_track = font_emoji = ImageFont.load_default()

    # Title
    draw.text((16, 10), "Hearts2Hearts Detector", font=font_title, fill=(255, 107, 157))

    # Status line — text then emoji separately so color emoji renders
    if member:
        status_text  = f"{member} detected  "
        status_color = (80, 255, 140)
    else:
        status_text  = "No member detected  "
        status_color = (85, 85, 119)

    draw.text((16, 38), status_text, font=font_status, fill=status_color)

    # Emoji — measure text width first to place it right after
    bbox    = draw.textbbox((0, 0), status_text, font=font_status)
    emoji_x = 16 + (bbox[2] - bbox[0])
    emoji   = emote if member else "🔍"
    try:
        draw.text((emoji_x, 38), emoji, font=font_emoji, embedded_color=True)
    except TypeError:
        draw.text((emoji_x, 38), emoji, font=font_emoji)

    # Now playing
    if track:
        draw.text((16, 90), f"♪  {track}", font=font_track, fill=(255, 107, 157))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    if not os.path.isdir(MEMBERS_DIR):
        os.makedirs(MEMBERS_DIR)
        print(f"Created '{MEMBERS_DIR}/' — add member photos and restart.")
        return

    print("Loading member face encodings...")
    known_encodings, known_names, member_emotes = load_member_encodings(MEMBERS_DIR)
    if not known_encodings:
        print(f"No valid photos found in '{MEMBERS_DIR}/'.")
        return
    print(f"Loaded {len(set(known_names))} member(s): {', '.join(set(known_names))}\n")

    print("Connecting to Spotify...")
    sp     = init_spotify()
    tracks = get_tracks(sp, ARTIST_NAME)
    print(f"Found {len(tracks)} {ARTIST_NAME} track(s).\n")

    # Start detection in background thread
    threading.Thread(
        target=detection_loop,
        args=(known_encodings, known_names, member_emotes, sp, tracks),
        daemon=True,
    ).start()

    print("Screen monitor active. Press Q in the status window to quit.")
    print("NOTE: grant Screen Recording in System Settings → Privacy & Security.\n")

    # Status display runs on main thread
    while True:
        with _state_lock:
            member = _current_member
            emote  = _current_emote
            track  = _current_track

        frame = make_status_frame(member, emote, track)
        cv2.imshow("H2H Screen Detector", frame)
        if cv2.waitKey(200) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
