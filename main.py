import os
import time
import threading

import cv2
import face_recognition
from dotenv import load_dotenv

from detector import best_match, draw_label, load_member_encodings
from spotify_helper import get_tracks, init_spotify, play_random_track

load_dotenv()

MEMBERS_DIR          = os.getenv("MEMBERS_DIR", "members")
ARTIST_NAME          = os.getenv("ARTIST_NAME", "Hearts2Hearts")
DETECTION_COOLDOWN   = int(os.getenv("DETECTION_COOLDOWN", "10"))
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.5"))

_PROCESS_EVERY_N_FRAMES = 3
_DETECTION_SCALE        = 0.5


def main():
    if not os.path.isdir(MEMBERS_DIR):
        os.makedirs(MEMBERS_DIR)
        print(f"Created '{MEMBERS_DIR}/' — add member photos there and restart.")
        return

    print("Loading member face encodings...")
    known_encodings, known_names, member_emotes = load_member_encodings(MEMBERS_DIR)
    if not known_encodings:
        print(f"No valid photos found in '{MEMBERS_DIR}/'. Add member photos first.")
        return
    print(f"Loaded {len(known_encodings)} member(s): {', '.join(known_names)}\n")

    print("Connecting to Spotify...")
    sp = init_spotify()
    tracks = get_tracks(sp, ARTIST_NAME)
    print(f"Found {len(tracks)} {ARTIST_NAME} track(s).\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera.")
        return

    print("Camera active — hold up a Hearts2Hearts photo. Press Q to quit.\n")

    # Shared state between main thread and recognition thread
    latest_frame   = None
    frame_lock     = threading.Lock()
    cached_results = []
    results_lock   = threading.Lock()
    last_triggered = 0
    spotify_lock   = threading.Lock()

    def recognition_worker():
        """Runs face recognition in the background, updates cached_results."""
        nonlocal last_triggered
        while True:
            with frame_lock:
                frame = latest_frame
            if frame is None:
                time.sleep(0.01)
                continue

            small   = cv2.resize(frame, (0, 0), fx=_DETECTION_SCALE, fy=_DETECTION_SCALE)
            rgb     = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            locs    = face_recognition.face_locations(rgb)
            encs    = face_recognition.face_encodings(rgb, locs)

            new_results = []
            member_found = False
            s = _DETECTION_SCALE

            for (top, right, bottom, left), enc in zip(locs, encs):
                x1 = int(left   / s)
                y1 = int(top    / s)
                x2 = int(right  / s)
                y2 = int(bottom / s)

                member, _ = best_match(known_encodings, known_names, enc, FACE_MATCH_THRESHOLD)

                if member is not None:
                    emote  = member_emotes[member]
                    label  = f"{member} detected"
                    color  = (0, 255, 100)
                    member_found = True

                    now = time.time()
                    with spotify_lock:
                        should_trigger = (now - last_triggered > DETECTION_COOLDOWN)
                        if should_trigger:
                            last_triggered = now

                    if should_trigger:
                        print(f"Detected: {member} {emote}! Triggering Spotify...")
                        threading.Thread(
                            target=play_random_track,
                            args=(sp, tracks, ARTIST_NAME),
                            daemon=True,
                        ).start()
                else:
                    label = "Unknown"
                    emote = "❓"
                    color = (80, 80, 255)

                new_results.append((x1, y1, x2, y2, label, emote, color))

            if not member_found:
                new_results.append(None)  # sentinel: no member

            with results_lock:
                cached_results.clear()
                cached_results.extend(new_results)

    # Start recognition thread
    worker = threading.Thread(target=recognition_worker, daemon=True)
    worker.start()

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        # Feed a new frame to the recognition thread every N frames
        if frame_count % _PROCESS_EVERY_N_FRAMES == 0:
            with frame_lock:
                latest_frame = frame.copy()

        # Draw cached results from the last recognition pass
        with results_lock:
            results_snapshot = list(cached_results)

        for result in results_snapshot:
            if result is None:
                continue
            x1, y1, x2, y2, label, emote, color = result
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)
            label_y = max(y1 - 36, 4)
            frame = draw_label(frame, label, emote, (x1, label_y), color=color)

        if not results_snapshot or all(r is None for r in results_snapshot):
            frame = draw_label(frame, "No member detected", "🔍", (16, 16), color=(180, 180, 180))

        cv2.imshow("Hearts2Hearts Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
