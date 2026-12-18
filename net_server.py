import json
import socket
import struct
import threading

import numpy as np

import config


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.target_speeds = (0.0, 0.0)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def handle_client(conn: socket.socket, addr, state: SharedState):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        role = recv_exact(conn, 1)
        print(f"[Server] Client {addr} connected with role={role.decode(errors='replace')}")
        while True:
            if role in (b"C", b"B"):
                nbytes, width, height = struct.unpack(">III", recv_exact(conn, 12))
                raw = recv_exact(conn, nbytes)
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                with state.lock:
                    state.latest_frame = frame
                    state.frame_id += 1
                    wl, wr = state.target_speeds
            elif role == b"M":
                if recv_exact(conn, 1) != b"G":
                    break
                with state.lock:
                    wl, wr = state.target_speeds
            else:
                break

            payload = json.dumps({"speed_left": float(wl), "speed_right": float(wr)}).encode("utf-8") + b"\n"
            conn.sendall(payload)
    except (ConnectionError, OSError) as exc:
        print(f"[Server] Client {addr} disconnected: {exc}")
    finally:
        conn.close()


def start_server(state: SharedState, host: str = config.HOST, port: int = config.PORT) -> threading.Thread:
    def _serve():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        print(f"[Server] Listening on {host}:{port}...")
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=handle_client, args=(conn, addr, state), daemon=True).start()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return t
