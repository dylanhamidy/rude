# Hearts2Hearts Face Detector

Built and tested on macOS.

tbh I don't even know what this app is even for, but if you put h2h member on camera, it detects who they are and play their random popular song on your spotify.

## How it works

Just give it photos of each member you want it to recognize. On the first run, it encodes all the faces and saves them to a local cache. After that, it runs in the background, comparing whatever faces it sees against those saved encodings. When it finds a match close enough, it detects who the member is and triggers Spotify.

There are two ways to run it. Camera mode uses your webcam in real time. Screen mode takes periodic screenshots of your display and scans those instead.

The face matching works by averaging distances across multiple photos of the same member, so if you save more than one photo per person, it gets more accurate. The cooldown setting controls how often it can trigger Spotify so it does not spam the same song repeatedly.

## Example

![Detection example](docs/example.png)

## Setup

Python 3.9, a Spotify Developer account, and photos of the members you want to detect.

```bash
# Create and activate a virtual environment
python3.9 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Add member photos under `members/<name>/`, for example `members/ian/1.png`. Multiple photos per member is preferred for better clasification. Supported formats: jpg, jpeg, png, webp.

## Configuration

Create a `.env` file in the project root:

```
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
ARTIST_NAME=Hearts2Hearts
DETECTION_COOLDOWN=10
FACE_MATCH_THRESHOLD=0.5
```

First get ur Spotify credentials from the Spotify Developer Dashboard. The redirect URI needs to match exactly what is set in the dashboard.

## Running

```bash
source venv/bin/activate

# Camera mode (webcam)
python main.py

# Screen mode (monitors your display)
python screen_detector.py
```

On first run it encodes all your member photos and saves a cache file. If you add or change photos, it re-encodes automatically the next time you run it.

## macOS notes

This was built and tested on macOS. A few things worth knowing if you run into issues:

Screen capture uses the `screencapture` CLI instead of `mss`, because `mss` causes a crash on this macOS build. The status window runs on the main thread via OpenCV for the same reason. If you are on a different OS, those parts would need to be swapped out.

Emoji labels in the detection overlay use Apple Color Emoji from `/System/Library/Fonts/`, so they render properly. On other platforms that font path would not exist.
