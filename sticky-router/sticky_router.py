#!/usr/bin/env python3
"""Conversation-affinity router with queue-aware spillover (Strata next02 fleet).

Each conversation is pinned to one card so its turns hit that card's in-VRAM
conversation cache. A pin is only honoured while its card is idle (no request
in flight); if the pinned card is busy the request spills to an idle card, and
if every card is busy it goes to the least-loaded one (shortest queue).

Spilling re-pins the conversation to the card that actually served it, so the
next turn prefers the card holding the freshest KV slot.

Fail-open: a pinned card that is unhealthy, or that returns 5xx before any byte
was sent, is skipped and the request is replayed on the next healthy card.
"""
import argparse
import hashlib
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = None
LOCK = threading.Lock()
PINS = {}                       # conversation key -> port
HEALTH = {}                     # port -> bool
IMAGES = {}                     # port -> bool (health says images: true)
INFLIGHT = {}                   # port -> outstanding requests (queue depth here)
SERVED = {}                     # port -> requests served since start
SPILLS = {"n": 0}
RR = {"i": 0}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
       "te", "trailers", "transfer-encoding", "upgrade"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def conversation_key(body):
    model = str(body.get("model", ""))
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        inp = body.get("input")
        if isinstance(inp, str):
            blob = model + "\x00" + inp
            return hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()[:16]
        return None
    opener = []
    for m in msgs:
        if not isinstance(m, dict):
            break
        opener.append(m)
        if m.get("role") not in ("system", "developer"):
            break
    if not opener:
        return None
    try:
        blob = model + "\x00" + json.dumps(opener, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()[:16]


def healthy_ports(need_vision=False):
    ports = [p for p in CFG.ports if HEALTH.get(p, True) and (IMAGES.get(p) or not need_vision)]
    if ports:
        return ports
    return list(CFG.ports) if not need_vision else []


def wants_vision(body):
    if not isinstance(body, dict):
        return False

    def parts_have_image(parts):
        if not isinstance(parts, list):
            return False
        for part in parts:
            if isinstance(part, dict):
                if part.get("type") in ("image_url", "image", "input_image"):
                    return True
                if "image_url" in part:
                    return True
        return False

    for m in body.get("messages") or []:
        if isinstance(m, dict) and parts_have_image(m.get("content")):
            return True
    inp = body.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict):
                if item.get("type") in ("input_image", "image_url"):
                    return True
                if parts_have_image(item.get("content")):
                    return True
    return False


def probe(port):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        raw = r.read()
        c.close()
        ok = r.status == 200 and b'"loaded": true' in raw.replace(b'"loaded":true', b'"loaded": true')
        try:
            info = json.loads(raw)
        except Exception:
            info = {}
        return ok, bool(info.get("images"))
    except Exception:
        return False, False


def monitor():
    while True:
        for p in CFG.ports:
            ok, images = probe(p)
            if HEALTH.get(p) != ok:
                log("hcu%s %s" % (CFG.port_to_gpu[p], "up" if ok else "DOWN"))
            if IMAGES.get(p) != images:
                log("hcu%s images %s" % (CFG.port_to_gpu[p], "on" if images else "off"))
            HEALTH[p] = ok
            IMAGES[p] = images
        time.sleep(CFG.probe_s)


def _hash_pick(cands, key):
    if len(cands) == 1:
        return cands[0]
    if key:
        idx = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % len(cands)
        return cands[idx]
    RR["i"] = (RR["i"] + 1) % len(cands)
    return cands[RR["i"]]


def reserve(port):
    INFLIGHT[port] = INFLIGHT.get(port, 0) + 1
    SERVED[port] = SERVED.get(port, 0) + 1


def release(port):
    n = INFLIGHT.get(port, 0) - 1
    INFLIGHT[port] = n if n > 0 else 0


def pick(key, need_vision=False, exclude=()):
    """Choose a card and reserve one in-flight slot on it.

    Priority: idle pinned card -> any idle card -> least-loaded card.
    """
    ports = [p for p in healthy_ports(need_vision) if p not in exclude]
    if not ports:
        return None
    with LOCK:
        pinned = PINS.get(key) if key else None
        idle = [p for p in ports if INFLIGHT.get(p, 0) == 0]
        if pinned in idle:
            port = pinned
        elif idle:
            port = _hash_pick(idle, key)
            if pinned is not None:
                SPILLS["n"] += 1
        else:
            lowest = min(INFLIGHT.get(p, 0) for p in ports)
            cands = [p for p in ports if INFLIGHT.get(p, 0) == lowest]
            port = _hash_pick(cands, key)
            if pinned is not None and pinned != port:
                SPILLS["n"] += 1
        if key:
            PINS[key] = port
            if len(PINS) > CFG.max_pins:
                for k in list(PINS)[: len(PINS) - CFG.max_pins]:
                    PINS.pop(k, None)
        reserve(port)
    return port


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        return self.rfile.read(n) if n > 0 else b""

    def _forward(self, port, body):
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Host"] = "127.0.0.1:%d" % port
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=CFG.timeout_s)
        try:
            c.request(self.command, self.path, body=body, headers=headers)
            r = c.getresponse()
        except Exception:
            c.close()
            raise
        return c, r

    def handle_one(self):
        body = self._body() if self.command in ("POST", "PUT", "PATCH") else b""
        key = None
        need_vision = False
        if body:
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    key = conversation_key(obj)
                    need_vision = wants_vision(obj)
            except Exception:
                pass
        tried = []
        last = None
        for attempt in range(CFG.retries):
            port = pick(key, need_vision, exclude=tried)
            if port is None:
                last = (503, "no vision-capable upstream" if need_vision else "no healthy upstream")
                break
            tried.append(port)
            started = time.time()
            try:
                c, r = self._forward(port, body)
            except Exception as e:
                with LOCK:
                    release(port)
                last = (502, "upstream %d unreachable: %s" % (port, type(e).__name__))
                HEALTH[port] = False
                log("retry %s %d %s" % (self.path, port, last[1]))
                continue
            if r.status >= 500 and attempt + 1 < CFG.retries:
                try:
                    r.read()
                except Exception:
                    pass
                c.close()
                with LOCK:
                    release(port)
                last = (r.status, "upstream %d returned %s" % (port, r.status))
                log("retry %s %d %s" % (self.path, port, last[1]))
                continue
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in HOP or k.lower() == "content-length":
                    continue
                self.send_header(k, v)
            self.send_header("X-Strata-Card", "hcu%d" % CFG.port_to_gpu[port])
            if key:
                self.send_header("X-Strata-Conversation", key)
            self.send_header("X-Strata-Inflight", str(INFLIGHT.get(port, 0)))
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sent = 0
            try:
                while True:
                    # Forward available bytes so SSE events reach the client immediately.
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                    sent += len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass
                c.close()
                with LOCK:
                    release(port)
            if CFG.verbose:
                log("%s %s key=%s card=hcu%d vision=%d status=%d bytes=%d %.2fs inflight=%d" % (
                    self.command, self.path, key, CFG.port_to_gpu[port],
                    int(need_vision), r.status, sent, time.time() - started,
                    INFLIGHT.get(port, 0)))
            return
        status, msg = last or (503, "no healthy upstream")
        raw = json.dumps({"error": {"message": msg, "type": "api_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.rstrip("/") in ("/router/status", "/status"):
            with LOCK:
                st = {
                    "ports": CFG.ports,
                    "gpus": {str(p): CFG.port_to_gpu[p] for p in CFG.ports},
                    "healthy": {str(p): HEALTH.get(p) for p in CFG.ports},
                    "images": {str(p): IMAGES.get(p) for p in CFG.ports},
                    "inflight": {str(p): INFLIGHT.get(p, 0) for p in CFG.ports},
                    "served": {str(p): SERVED.get(p, 0) for p in CFG.ports},
                    "pins": len(PINS),
                    "spills": SPILLS["n"],
                }
            raw = json.dumps(st).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.handle_one()

    do_POST = do_PUT = do_PATCH = do_DELETE = handle_one


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18668)
    ap.add_argument("--ports", default="18664,18665,18666,18667")
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--timeout-s", type=int, default=1800)
    ap.add_argument("--probe-s", type=int, default=30)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--max-pins", type=int, default=200000)
    ap.add_argument("--verbose", action="store_true")
    CFG = ap.parse_args()
    CFG.ports = [int(x) for x in CFG.ports.split(",")]
    gpus = [int(x) for x in CFG.gpus.split(",")]
    CFG.port_to_gpu = dict(zip(CFG.ports, gpus))
    for p in CFG.ports:
        HEALTH[p] = True
        IMAGES[p] = False
        INFLIGHT[p] = 0
        SERVED[p] = 0
    threading.Thread(target=monitor, daemon=True).start()
    log("sticky router on %s:%d -> %s (idle-first spillover)" % (CFG.host, CFG.port, CFG.ports))
    Server((CFG.host, CFG.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
