from __future__ import annotations

import os
import sys
import threading
import time
from typing import Iterator, Optional, Union
import cv2 as cv
import numpy as np
from ..types import Frame

FRAME_WIDTH, FRAME_HEIGHT = 1280, 720


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
STREAM_PREFIXES = ("http://", "https://", "rtsp://")


def parse_source(source: Union[int, str]) -> Union[int, str]:
    if isinstance(source, int):
        return source
    text = str(source).strip()
    return int(text) if text.isdigit() else text


def is_stream(source: Union[int, str]) -> bool:
    return isinstance(source, str) and source.lower().startswith(STREAM_PREFIXES)


def list_images(folder: str) -> list[str]:
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTENSIONS))
    return [os.path.join(folder, n) for n in names]

class VideoSource:

    def __init__(self, source: Union[int, str], mirror: bool = False, width: int = FRAME_WIDTH,
                 height: int = FRAME_HEIGHT, loop: bool = False, threaded: Optional[bool] = None,
                 timeout: float = 5.0) -> None:
        self.source = parse_source(source)
        self.mirror = mirror                 
                                           
        self.size = (width, height)            
        self.loop = loop
        self.timeout = timeout

        self._index = 0                        
        self._released = False
        self._cap: Optional[cv.VideoCapture] = None
        self._files: list[str] = []
        self._file_pos = 0
        self._thread: Optional[threading.Thread] = None

        if isinstance(self.source, int):
            self.kind = "camera"
        elif is_stream(self.source):
            self.kind = "stream"
        elif os.path.isdir(self.source):
            self.kind = "folder"
        elif os.path.isfile(self.source) and self.source.lower().endswith(IMAGE_EXTENSIONS):   
            self.kind = "folder"            
        elif os.path.isfile(self.source):
            self.kind = "video"
        else:
            raise FileNotFoundError(f"Source not found: {self.source!r} "
                                    f"(expected a camera index, a URL, a video file or an image folder)")

        if self.kind == "folder":
            self._files = list_images(self.source) if os.path.isdir(self.source) else [self.source]
            if not self._files:
                raise IOError(f"No images ({', '.join(IMAGE_EXTENSIONS)}) in folder: {self.source}")
        else:
            self._cap = self._open_capture()

        self.threaded = self.is_live if threaded is None else (threaded and self.is_live)
        if self.threaded:
            self._start_thread()

    @property
    def is_live(self) -> bool:
        return self.kind in ("camera", "stream")

    @property
    def native_size(self) -> Optional[tuple[int, int]]:
        if self._cap is None:
            return None
        return int(self._cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> Optional[Frame]:
        if self._released:
            return None
        item = self._read_from_thread() if self.threaded else self._read_direct()
        if item is None:
            return None
        image, timestamp = item 
        frame = Frame(image=self._fit(image), index=self._index, timestamp=timestamp)
        self._index += 1
        return frame

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()

    def __iter__(self) -> Iterator[Frame]:
        return iter(self.read, None)

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.release()

    def describe(self) -> str:
        return f"VideoSource {self.source} kind={self.kind} threaded={self.threaded} loop={self.loop}"

    def _open_capture(self) -> cv.VideoCapture:
        if self.kind == "camera":
            cap = cv.VideoCapture(self.source)
            if not cap.isOpened() and os.name == "nt":
                cap.release()
                cap = cv.VideoCapture(self.source, cv.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv.CAP_PROP_FRAME_WIDTH, self.size[0])     
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.size[1])    
                cap.set(cv.CAP_PROP_FPS, 30)
        else:
            cap = cv.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            raise IOError(f"Could not open {self.kind}: {self.source!r}")
        return cap

    def _read_direct(self) -> Optional[tuple[np.ndarray, float]]:
        if self.kind == "folder":
            return self._read_next_image()

        ok, image = self._cap.read()
        if not ok and self.kind == "video" and self.loop:     
            self._cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            ok, image = self._cap.read()
        if not ok:
            return None
        return image, time.perf_counter()

    def _read_next_image(self) -> Optional[tuple[np.ndarray, float]]:
        for _ in range(len(self._files)):                   
            if self._file_pos >= len(self._files):               
                if not self.loop:
                    return None
                self._file_pos = 0
            path = self._files[self._file_pos]
            self._file_pos += 1
            image = cv.imread(path)                             
            if image is not None:
                return image, time.perf_counter()
            print(f"VideoSource: skipping unreadable image {path}", file=sys.stderr)
        return None

    def _start_thread(self) -> None:
        self._lock = threading.Lock()
        self._new_frame = threading.Event() 
        self._stop = threading.Event()
        self._latest: Optional[tuple[np.ndarray, float]] = None
        self._failed = False
        self._thread = threading.Thread(target=self._reader_loop, name="VideoSourceReader", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            ok, image = self._cap.read()
            timestamp = time.perf_counter()         
            with self._lock:
                if not ok:
                    self._failed = True             
                    self._new_frame.set()          
                    return
                self._latest = (image, timestamp)    
                self._new_frame.set()                 

    def _read_from_thread(self) -> Optional[tuple[np.ndarray, float]]:
        if not self._new_frame.wait(self.timeout):
            print(f"VideoSource: no frame from {self.source!r} for {self.timeout:.0f} s", file=sys.stderr)
            return None
        with self._lock:
            item, self._latest = self._latest, None
            self._new_frame.clear()
        return item                               

    def _fit(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        width, height = self.size
        if (w, h) == (width, height):
            return image
        scale = min(width / w, height / h)
        new_w, new_h = round(w * scale), round(h * scale)
        image = cv.resize(image, (new_w, new_h), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
        top, left = (height - new_h) // 2, (width - new_w) // 2
        return cv.copyMakeBorder(image, top, height - new_h - top, left, width - new_w - left,
                                 cv.BORDER_CONSTANT, value=0)


def _demo(source: Union[int, str]) -> None:
    src = VideoSource(source, loop=True)
    print(src.describe(), "native size:", src.native_size)
    last = time.perf_counter()
    fps = 0.0
    try:
        while True:                                                
            frame = src.read()
            if frame is None:
                break
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)          
            last = now
            age_ms = (now - frame.timestamp) * 1000          
            view = frame.image.copy()
            cv.putText(view, f"#{frame.index}  {fps:5.1f} FPS  age {age_ms:4.0f} ms  {view.shape[1]}x{view.shape[0]}",
                       (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv.LINE_AA)
            cv.imshow("VideoSource", view)
            key = cv.waitKey(1 if src.is_live else 30) & 0xFF
            if key in (27, ord("q")):
                break
    finally:                                                   
        src.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    _demo(sys.argv[1] if len(sys.argv) > 1 else 0)