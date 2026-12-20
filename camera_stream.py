import os

# Must be set BEFORE cv2 opens any stream: TCP + low delay
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000"
)

import threading
import time

import cv2


class ThreadedCamera:
    """Reads the camera in the background and keeps only the NEWEST frame.
    Reconnects automatically if the signal is lost."""

    def __init__(self, src):
        self.src = src
        self.frame = None
        self.frame_id = 0
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fails = 0
            while self.running and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:      # signal lost -> reconnect
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                with self.cond:
                    self.frame = frame
                    self.frame_id += 1
                    self.cond.notify_all()
            cap.release()
            time.sleep(2)               # wait, then reconnect

    # ---- same style as cv2.VideoCapture so run_playback() works unchanged
    def read(self, timeout=15):
        """Wait for a NEW frame. Returns (ok, frame)."""
        with self.cond:
            last = getattr(self, "_last_id", 0)
            end = time.time() + timeout
            while self.frame_id == last:
                left = end - time.time()
                if left <= 0:
                    return False, None
                self.cond.wait(left)
            self._last_id = self.frame_id
            return True, self.frame.copy()

    def grab(self):
        return True                     # not needed, thread already drops frames

    def isOpened(self):
        return True

    def release(self):
        pass                            # connection is shared, kept alive