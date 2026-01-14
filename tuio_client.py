import threading
from dataclasses import dataclass
from typing import Dict, Optional, Any
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

def _to_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    return str(x)

@dataclass
class TuioObj:
    session_id: int
    fiducial_id: int
    x: float
    y: float
    angle: float

class TuioState:
    def __init__(self):
        self.lock = threading.Lock()
        self.objects: Dict[int, TuioObj] = {}
        self.alive_sessions = set()

    def set_obj(self, session_id, fiducial_id, x, y, angle):
        with self.lock:
            sid = int(session_id)
            fid = int(fiducial_id)
            self.objects[sid] = TuioObj(sid, fid, float(x), float(y), float(angle))

    def set_alive(self, sessions):
        with self.lock:
            self.alive_sessions = set(int(s) for s in sessions) if sessions else set()
            dead = [sid for sid in self.objects.keys() if sid not in self.alive_sessions]
            for sid in dead:
                self.objects.pop(sid, None)

    def snapshot(self):
        with self.lock:
            return dict(self.objects)

class TuioClient:
    def __init__(self, ip: str, port: int, state: TuioState, debug: bool=False):
        self.state = state
        self.ip = ip
        self.port = port
        self.debug = debug
        self._thread: Optional[threading.Thread] = None
        self._server: Optional[BlockingOSCUDPServer] = None

    def start(self):
        try:
            disp = Dispatcher()
            disp.map("/tuio/2Dobj", self._on_2dobj)   # TUIO objects
            disp.map("/tuio/2Dcur", self._on_ignore) # ignore cursors
            disp.map("/tuio/*", self._on_ignore)  # catch-all for other TUIO messages

            self._server = BlockingOSCUDPServer((self.ip, self.port), disp)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            if self.debug:
                print(f"TUIO client started on {self.ip}:{self.port}")
        except Exception as e:
            if self.debug:
                print(f"TUIO client start error: {e}")
            raise

    def stop(self):
        if self._server:
            try:
                # Shutdown the server properly - this will stop serve_forever()
                self._server.shutdown()
            except Exception as e:
                if self.debug:
                    print(f"TUIO shutdown error: {e}")
            try:
                # Close the server socket
                self._server.server_close()
            except Exception as e:
                if self.debug:
                    print(f"TUIO server_close error: {e}")
            self._server = None
        # Wait for thread to finish (with timeout)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _on_ignore(self, addr, *args):
        if self.debug:
            print("IGN", addr, args)

    def _on_2dobj(self, addr, *args):
        if not args:
            return

        cmd = _to_str(args[0])
        if self.debug:
            print("TUIO", addr, cmd, args)

        if cmd == "set":
            # set s_id f_id x y a ...
            if len(args) >= 6:
                self.state.set_obj(args[1], args[2], args[3], args[4], args[5])

        elif cmd == "alive":
            # alive s_id s_id ...
            self.state.set_alive(args[1:])
        # fseq ignored
