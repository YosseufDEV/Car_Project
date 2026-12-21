from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

def _normalize_connect_host(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned in ("", "0.0.0.0", "::", "*"):
        return "127.0.0.1"
    return cleaned


try:
    import config
    DEFAULT_HOST = _normalize_connect_host(getattr(config, "HOST", "127.0.0.1"))
    DEFAULT_PORT = int(getattr(config, "PORT", 5005))
except ImportError:
    DEFAULT_HOST = "127.0.0.1"
    DEFAULT_PORT = 5005

VALID_URL_SCHEMES = ("http", "https", "rtsp", "rtsps")


def _usb_backends() -> list[tuple[str, int]]:
    candidates: list[tuple[str, int]] = []
    if sys.platform.startswith("win"):
        for name in ("CAP_DSHOW", "CAP_MSMF"):
            if hasattr(cv2, name):
                candidates.append((name, getattr(cv2, name)))
    elif sys.platform.startswith("linux"):
        if hasattr(cv2, "CAP_V4L2"):
            candidates.append(("CAP_V4L2", cv2.CAP_V4L2))
    elif sys.platform == "darwin":
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            candidates.append(("CAP_AVFOUNDATION", cv2.CAP_AVFOUNDATION))
    candidates.append(("CAP_ANY", cv2.CAP_ANY))
    return candidates


def _set_quiet_cv_logging():
    try:
        prev = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        return prev
    except AttributeError:
        return None


def _restore_cv_logging(prev):
    if prev is not None:
        try:
            cv2.utils.logging.setLogLevel(prev)
        except AttributeError:
            pass


def validate_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in VALID_URL_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"Invalid stream URL '{cleaned}'. Expected http://, https://, rtsp://, or rtsps:// URL."
        )
    return cleaned


def is_snapshot_url(url: str) -> bool:
    path = urllib.parse.urlparse(url).path.lower()
    return path.endswith((".jpg", ".jpeg"))


def open_usb_capture(index: int, req_width: int = 0, req_height: int = 0):
    for name, backend in _usb_backends():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if req_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_width)
        if req_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_height)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap, name, frame
        cap.release()
    return None, "", None


def open_stream_capture(url: str):
    if url.lower().startswith(("rtsp://", "rtsps://")):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

    params: list[int] = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000])

    backends: list[tuple[str, int]] = []
    if hasattr(cv2, "CAP_FFMPEG"):
        backends.append(("CAP_FFMPEG", cv2.CAP_FFMPEG))
    backends.append(("CAP_ANY", cv2.CAP_ANY))

    for name, backend in backends:
        try:
            cap = cv2.VideoCapture(url, backend, params) if params else cv2.VideoCapture(url, backend)
        except TypeError:
            cap = cv2.VideoCapture(url, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap, name, frame
        cap.release()
    return None, "", None


def fetch_snapshot(url: str, timeout_s: float = 3.0) -> np.ndarray | None:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        data = resp.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    return frame


def list_usb_cameras(max_index: int = 6) -> list[tuple[int, int, int, str]]:
    found: list[tuple[int, int, int, str]] = []
    prev_log = _set_quiet_cv_logging()
    try:
        for idx in range(max_index):
            cap, backend, frame = open_usb_capture(idx)
            if cap is not None and frame is not None:
                h, w = frame.shape[:2]
                found.append((idx, w, h, backend))
                cap.release()
    finally:
        _restore_cv_logging(prev_log)
    return found


class LatestFrameCapture:
    """Continuously grabs frames in a background thread so old buffered frames are dropped."""

    def __init__(
        self,
        source_kind: str,
        source: int | str,
        req_width: int = 0,
        req_height: int = 0,
    ):
        self.source_kind = source_kind  # "usb", "stream", or "snapshot"
        self.source = source
        self.req_width = req_width
        self.req_height = req_height

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0

        self.backend = ""
        self.status = "starting"
        self.last_error = ""

    def start(self):
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)

    def get_latest(self, last_id: int) -> tuple[int, np.ndarray | None]:
        with self._lock:
            if self._frame is None or self._frame_id == last_id:
                return last_id, None
            return self._frame_id, self._frame.copy()

    def get_state(self) -> tuple[str, str, str]:
        with self._lock:
            return self.status, self.backend, self.last_error

    def _publish(self, frame: np.ndarray, backend: str):
        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self.backend = backend
            self.status = "connected"
            self.last_error = ""

    def _set_status(self, status: str, error: str = ""):
        with self._lock:
            self.status = status
            self.last_error = error

    def _reader_loop(self):
        if self.source_kind == "snapshot":
            self._snapshot_loop()
        else:
            self._capture_loop()

    def _snapshot_loop(self):
        url = str(self.source)
        while not self._stop.is_set():
            try:
                frame = fetch_snapshot(url)
                if frame is None:
                    raise ValueError("Empty or invalid JPEG frame")
                self._publish(frame, "HTTP_JPEG")
            except Exception as exc:
                self._set_status("reconnecting", str(exc))
                self._stop.wait(0.75)

    def _capture_loop(self):
        cap = None
        fail_streak = 0
        try:
            while not self._stop.is_set():
                if cap is None:
                    self._set_status("connecting")
                    if self.source_kind == "usb":
                        cap, backend, first = open_usb_capture(
                            int(self.source), self.req_width, self.req_height
                        )
                    else:
                        cap, backend, first = open_stream_capture(str(self.source))

                    if cap is None or first is None:
                        self._set_status(
                            "reconnecting",
                            f"Cannot open {self.source_kind} source {self.source}",
                        )
                        self._stop.wait(1.0)
                        continue

                    fail_streak = 0
                    self._publish(first, backend)

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    fail_streak += 1
                    if fail_streak >= 5:
                        self._set_status("reconnecting", "Stream read failed; reopening...")
                        cap.release()
                        cap = None
                        self._stop.wait(0.5)
                    else:
                        self._stop.wait(0.02)
                    continue

                fail_streak = 0
                self._publish(frame, self.backend)
        finally:
            if cap is not None:
                cap.release()


def transform_frame(
    frame: np.ndarray,
    max_width: int,
    rotate_deg: int,
    flip_h: bool,
    flip_v: bool,
) -> np.ndarray:
    out = frame
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)

    if rotate_deg == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rotate_deg == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)

    if max_width > 0 and out.shape[1] > max_width:
        scale = float(max_width) / float(out.shape[1])
        new_w = max(2, int(round(out.shape[1] * scale)) & ~1)
        new_h = max(2, int(round(out.shape[0] * scale)) & ~1)
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(out, dtype=np.uint8)


class MazeServerClient:
    """TCP client matching net_server.py role 'C' (>III header + raw BGR + JSON line ACK)."""

    def __init__(self, host: str, port: int, timeout_s: float = 5.0):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.sock: socket.socket | None = None
        self._rx_buf = bytearray()

    @property
    def connected(self) -> bool:
        return self.sock is not None

    def connect(self):
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(b"C")
        self.sock = sock
        self._rx_buf.clear()

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self._rx_buf.clear()

    def _recv_line(self) -> bytes:
        assert self.sock is not None
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return line
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("Server closed connection")
            self._rx_buf.extend(chunk)
            if len(self._rx_buf) > 65536:
                raise ValueError("Unexpected response size from server")

    def send_frame(self, frame: np.ndarray) -> dict | None:
        if self.sock is None:
            raise ConnectionError("Not connected")
        h, w = frame.shape[:2]
        raw = frame.tobytes()
        header = struct.pack(">III", len(raw), w, h)
        self.sock.sendall(header)
        self.sock.sendall(raw)
        line = self._recv_line()
        try:
            return json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None


def prompt_source() -> tuple[str, int | str]:
    if not sys.stdin.isatty():
        raise SystemExit(
            "No source specified. Pass --index <N> for USB or --url <URL> for network."
        )

    print("Select phone camera input:")
    print("  1) USB camera (USB webcam mode / DroidCam USB / Iriun / Camo)")
    print("  2) Network stream URL (same Wi-Fi HTTP/RTSP/JPEG, or adb-forwarded USB)")
    choice = input("Choice [1/2]: ").strip()

    if choice == "1":
        print("[USB] Probing camera indices 0..5...")
        cams = list_usb_cameras(6)
        if not cams:
            raise SystemExit("No USB cameras detected. Check connection or try --index <N> manually.")
        for idx, w, h, backend in cams:
            print(f"  [{idx}] {w}x{h} ({backend})")
        default_idx = cams[0][0]
        raw = input(f"Camera index [{default_idx}]: ").strip()
        return "usb", int(raw) if raw else default_idx

    if choice == "2":
        print("Examples:")
        print("  Android IP Webcam : http://192.168.1.25:8080/video   (or /shot.jpg)")
        print("  DroidCam Wi-Fi    : http://192.168.1.25:4747/video")
        print("  ADB USB tunnel    : http://127.0.0.1:8080/video")
        print("  RTSP stream       : rtsp://192.168.1.25:8554/stream")
        url = validate_url(input("Stream URL: "))
        return ("snapshot" if is_snapshot_url(url) else "stream"), url

    raise SystemExit("Cancelled.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Stream a phone camera (USB or same-network URL) into maze_bot main.py."
    )
    p.add_argument(
        "--mode",
        choices=("auto", "usb", "network"),
        default="auto",
        help="Input mode (auto infers from --index / --url, or prompts interactively).",
    )
    p.add_argument("--index", type=int, default=None, help="USB webcam device index (e.g. 0 or 1).")
    p.add_argument("--url", type=str, default=None, help="Network HTTP/MJPEG, RTSP, or .jpg snapshot URL.")
    p.add_argument("--list-usb", action="store_true", help="Probe available USB camera indices and exit.")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"maze_bot server host (default: {DEFAULT_HOST}).")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"maze_bot server port (default: {DEFAULT_PORT}).")
    p.add_argument("--req-width", type=int, default=0, help="Requested USB capture width (0 = camera default).")
    p.add_argument("--req-height", type=int, default=0, help="Requested USB capture height (0 = camera default).")
    p.add_argument("--max-width", type=int, default=960, help="Resize sent frames down to this width (0 = native).")
    p.add_argument("--fps", type=float, default=30.0, help="Max send rate in frames per second.")
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0, help="Rotate frame clockwise.")
    p.add_argument("--flip-h", action="store_true", help="Mirror frame horizontally.")
    p.add_argument("--flip-v", action="store_true", help="Flip frame vertically.")
    p.add_argument("--preview", action="store_true", help="Show a local preview window (press 'q' to quit).")
    p.add_argument("--no-send", action="store_true", help="Preview only; do not connect to maze_bot server.")
    return p.parse_args()


def resolve_source(args) -> tuple[str, int | str]:
    if args.mode == "usb":
        return "usb", 0 if args.index is None else args.index
    if args.mode == "network":
        if not args.url:
            raise SystemExit("--mode network requires --url <stream_url>.")
        url = validate_url(args.url)
        return ("snapshot" if is_snapshot_url(url) else "stream"), url
    if args.url:
        url = validate_url(args.url)
        return ("snapshot" if is_snapshot_url(url) else "stream"), url
    if args.index is not None:
        return "usb", args.index
    return prompt_source()


def main():
    args = parse_args()

    if args.list_usb:
        cams = list_usb_cameras(6)
        if not cams:
            print("No USB cameras found (indices 0..5).")
        else:
            for idx, w, h, backend in cams:
                print(f"Index {idx}: {w}x{h} ({backend})")
        return

    source_kind, source = resolve_source(args)
    print(f"[PhoneCam] Source: {source_kind} -> {source}")

    capture = LatestFrameCapture(source_kind, source, args.req_width, args.req_height)
    capture.start()

    show_preview = args.preview or args.no_send
    win_name = "Phone Camera Input"
    if show_preview:
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    client = None if args.no_send else MazeServerClient(args.host, args.port)
    if client is not None:
        print(f"[PhoneCam] Target maze_bot server: {args.host}:{args.port}")
    else:
        print("[PhoneCam] Preview-only mode (--no-send).")

    min_interval = 1.0 / max(args.fps, 1.0)
    last_frame_id = -1
    last_send_t = 0.0
    last_connect_try = 0.0
    last_log_t = time.monotonic()
    frames_sent_window = 0
    last_frame_shape = (0, 0)

    try:
        while True:
            now = time.monotonic()

            if client is not None and not client.connected and (now - last_connect_try) >= 1.5:
                last_connect_try = now
                try:
                    client.connect()
                    print(f"[PhoneCam] Connected to {args.host}:{args.port} (role=C).")
                except OSError as exc:
                    print(f"[PhoneCam] Waiting for maze_bot server ({exc})...")

            fid, raw_frame = capture.get_latest(last_frame_id)
            if raw_frame is not None and (now - last_send_t) >= min_interval:
                last_frame_id = fid
                frame = transform_frame(
                    raw_frame, args.max_width, args.rotate, args.flip_h, args.flip_v
                )
                last_frame_shape = (frame.shape[1], frame.shape[0])

                if client is not None and client.connected:
                    try:
                        client.send_frame(frame)
                        frames_sent_window += 1
                    except (ConnectionError, OSError, ValueError) as exc:
                        print(f"[PhoneCam] Lost server connection ({exc}). Retrying...")
                        client.close()

                last_send_t = now

                if show_preview:
                    preview = frame.copy()
                    cam_status, backend, _ = capture.get_state()
                    srv_txt = "NO_SEND" if client is None else ("SENT" if client.connected else "WAIT_SRV")
                    hud = f"{source_kind}:{cam_status}({backend}) | {frame.shape[1]}x{frame.shape[0]} | {srv_txt}"
                    cv2.putText(preview, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow(win_name, preview)
            else:
                time.sleep(0.005)

            if (now - last_log_t) >= 2.0:
                cam_status, backend, last_err = capture.get_state()
                fps_out = frames_sent_window / max(now - last_log_t, 1e-3)
                frames_sent_window = 0
                last_log_t = now
                w, h = last_frame_shape
                srv_state = "off" if client is None else ("connected" if client.connected else "waiting")
                extra = f" | err={last_err}" if last_err and cam_status != "connected" else ""
                print(
                    f"[PhoneCam] cam={cam_status}({backend or '-'}) | {w}x{h} | "
                    f"send={fps_out:.1f}fps | server={srv_state}{extra}"
                )

            if show_preview:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
        if client is not None:
            client.close()
        if show_preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
