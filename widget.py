"""
Status widget for the H2H detector.

"""

import queue
import tkinter as tk


_BG         = "#0f0f1a"
_ACCENT     = "#ff6b9d"
_TEXT_COLOR = "#ffffff"
_DIM_COLOR  = "#555577"
_FONT       = "Helvetica Neue"


class StatusWidget:
    def __init__(self):
        self._queue = queue.Queue()
        self._root  = None

    # ── Thread-safe update methods (call from any thread) ──────────────────────

    def set_detected(self, member: str, emote: str):
        self._queue.put(("detected", member, emote))

    def set_idle(self):
        self._queue.put(("idle",))

    def set_playing(self, track_name: str):
        self._queue.put(("playing", track_name))

    # ── Call from main thread — blocks until window is closed ─────────────────

    def start(self):
        root = tk.Tk()
        self._root = root
        root.title("H2H Detector")
        root.geometry("320x110")
        root.resizable(False, False)
        root.attributes("-topmost", True)
        root.configure(bg=_BG)

        tk.Label(
            root, text="Hearts2Hearts Detector",
            font=(_FONT, 11, "bold"), bg=_BG, fg=_ACCENT,
        ).pack(pady=(10, 2))

        self._status_var = tk.StringVar(value="No member detected  🔍")
        self._status_lbl = tk.Label(
            root, textvariable=self._status_var,
            font=(_FONT, 13), bg=_BG, fg=_DIM_COLOR,
        )
        self._status_lbl.pack()

        self._track_var = tk.StringVar(value="")
        tk.Label(
            root, textvariable=self._track_var,
            font=(_FONT, 9), bg=_BG, fg=_ACCENT,
        ).pack(pady=(2, 0))

        root.after(100, self._poll)
        root.mainloop()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _poll(self):
        try:
            while True:
                msg  = self._queue.get_nowait()
                kind = msg[0]

                if kind == "detected":
                    _, member, emote = msg
                    self._status_var.set(f"{member} detected  {emote}")
                    self._status_lbl.configure(fg=_TEXT_COLOR)

                elif kind == "idle":
                    self._status_var.set("No member detected  🔍")
                    self._status_lbl.configure(fg=_DIM_COLOR)
                    self._track_var.set("")

                elif kind == "playing":
                    _, track = msg
                    self._track_var.set(f"♪  {track}")

        except queue.Empty:
            pass

        self._root.after(100, self._poll)


widget = StatusWidget()
