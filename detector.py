import os
import pickle
from collections import defaultdict

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CACHE_FILE = ".encodings_cache.pkl"

EMOTE_POOL = ["💖", "🌸", "💝", "🦋", "✨", "💫", "🌷", "🍓", "🎀", "💗"]

_TEXT_FONT_PATH  = "/System/Library/Fonts/Supplemental/Arial.ttf"
_EMOJI_FONT_PATH = "/System/Library/Fonts/Apple Color Emoji.ttc"


def _image_manifest(members_dir: str) -> dict:
    """
    Build a dict of {image_path: mtime} for all member images.
    Used to detect whether anything changed since the last cache.
    """
    manifest = {}
    _EXTS = (".jpg", ".jpeg", ".png", ".webp")

    for entry in sorted(os.listdir(members_dir)):
        path = os.path.join(members_dir, entry)
        if os.path.isdir(path):
            for f in sorted(os.listdir(path)):
                if f.lower().endswith(_EXTS):
                    fp = os.path.join(path, f)
                    manifest[fp] = os.path.getmtime(fp)
        elif entry.lower().endswith(_EXTS):
            manifest[path] = os.path.getmtime(path)

    return manifest


def _encode_images(members_dir: str):
    """Encode all member images from scratch. Returns (encodings, names, emotes)."""
    _EXTS = (".jpg", ".jpeg", ".png", ".webp")
    encodings, names, emotes = [], [], {}
    counts = defaultdict(int)

    entries = sorted(os.listdir(members_dir))

    # Assign emotes in discovery order
    member_order = []
    for entry in entries:
        path = os.path.join(members_dir, entry)
        if os.path.isdir(path):
            member_order.append(entry)
        elif entry.lower().endswith(_EXTS):
            member_order.append(os.path.splitext(entry)[0])
    for i, name in enumerate(member_order):
        emotes[name] = EMOTE_POOL[i % len(EMOTE_POOL)]

    for entry in entries:
        path = os.path.join(members_dir, entry)

        if os.path.isdir(path):
            member_name = entry
            for img_file in sorted(f for f in os.listdir(path) if f.lower().endswith(_EXTS)):
                img_path = os.path.join(path, img_file)
                img   = face_recognition.load_image_file(img_path)
                found = face_recognition.face_encodings(img)
                if found:
                    encodings.append(found[0])
                    names.append(member_name)
                    counts[member_name] += 1
                else:
                    print(f"  Warning: no face in {img_path}, skipping")

        elif entry.lower().endswith(_EXTS):
            member_name = os.path.splitext(entry)[0]
            img   = face_recognition.load_image_file(path)
            found = face_recognition.face_encodings(img)
            if found:
                encodings.append(found[0])
                names.append(member_name)
                counts[member_name] += 1
            else:
                print(f"  Warning: no face in {path}, skipping")

    for member, count in counts.items():
        print(f"  Encoded: {member} {emotes[member]} ({count} image{'s' if count > 1 else ''})")

    return encodings, names, emotes


def load_member_encodings(members_dir: str):
    """
    Load encodings from cache if images haven't changed, otherwise re-encode
    and save a fresh cache.

    Returns (encodings, names, emotes).
    """
    current_manifest = _image_manifest(members_dir)

    # Try loading cache
    if os.path.exists(_CACHE_FILE):
        with open(_CACHE_FILE, "rb") as f:
            cache = pickle.load(f)

        if cache.get("manifest") == current_manifest:
            print("  Using cached encodings (no image changes detected).")
            return cache["encodings"], cache["names"], cache["emotes"]

        print("  Image changes detected — re-encoding...")
    else:
        print("  No cache found — encoding images for the first time...")

    encodings, names, emotes = _encode_images(members_dir)

    with open(_CACHE_FILE, "wb") as f:
        pickle.dump({
            "manifest":  current_manifest,
            "encodings": encodings,
            "names":     names,
            "emotes":    emotes,
        }, f)
    print("  Encodings saved to cache.")

    return encodings, names, emotes


def best_match(known_encodings: list, known_names: list, face_enc, threshold: float):
    """
    Compare a face encoding against all known encodings.
    Groups distances by member name and picks the member with the lowest
    average distance. Returns (member_name, avg_distance) or (None, 1.0).
    """
    if not known_encodings:
        return None, 1.0

    distances = face_recognition.face_distance(known_encodings, face_enc)

    # Group distances by member
    member_distances = defaultdict(list)
    for name, dist in zip(known_names, distances):
        member_distances[name].append(dist)

    # Best member = lowest average distance across all their images
    best_member = min(member_distances, key=lambda m: sum(member_distances[m]) / len(member_distances[m]))
    avg_dist    = sum(member_distances[best_member]) / len(member_distances[best_member])

    if avg_dist <= threshold:
        return best_member, avg_dist
    return None, avg_dist


def _render_emoji(emoji_char: str, size: int):
    """Render an emoji onto its own RGBA canvas and return it."""
    try:
        font = ImageFont.truetype(_EMOJI_FONT_PATH, size)
    except OSError:
        return None

    canvas = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    draw   = ImageDraw.Draw(canvas)
    try:
        draw.text((0, 0), emoji_char, font=font, embedded_color=True)
    except TypeError:
        draw.text((0, 0), emoji_char, font=font)

    bbox = canvas.getbbox()
    if not bbox:
        return None
    return canvas.crop(bbox)


def draw_label(frame, text: str, emoji: str, position: tuple, color=(0, 255, 100), font_size=28):
    """Render a text + emoji label onto a cv2 frame using PIL."""
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")

    try:
        text_font = ImageFont.truetype(_TEXT_FONT_PATH, font_size)
    except OSError:
        text_font = ImageFont.load_default()

    # Measure text
    tmp  = ImageDraw.Draw(pil_img)
    bbox = tmp.textbbox((0, 0), text, font=text_font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    x, y  = position
    pad   = 6

    # Render emoji onto its own canvas
    emoji_img = _render_emoji(emoji, font_size)
    emoji_w   = emoji_img.width if emoji_img else 0

    # Semi-transparent background pill
    bg = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    ImageDraw.Draw(bg).rounded_rectangle(
        [x - pad, y - pad, x + text_w + emoji_w + pad * 3, y + text_h + pad],
        radius=8,
        fill=(0, 0, 0, 160),
    )
    pil_img = Image.alpha_composite(pil_img, bg)

    # Draw text
    ImageDraw.Draw(pil_img).text((x, y), text, font=text_font, fill=(*color, 255))

    # Paste emoji image directly (avoids font compositing issues)
    if emoji_img:
        emoji_y = y + (text_h - emoji_img.height) // 2
        pil_img.paste(emoji_img, (x + text_w + pad, emoji_y), emoji_img)

    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
