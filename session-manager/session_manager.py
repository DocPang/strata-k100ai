#!/usr/bin/env python3
"""Strata KV session manager.

Sits between LiteLLM and one strata engine. Keeps the engine's VRAM slot holding
the *right* conversation by moving conversation state between the engine
(slot save/restore) and an out-of-VRAM pool (tmpfs + SSD).

Design rules:
  * FAIL OPEN. Any error in the session logic is logged and the request is
    forwarded unchanged. This layer must never break serving.
  * The engine's own conversation cache already parks the last N conversations
    in RAM for free, so the manager only intervenes for conversations outside
    that hot set (long tail) or after a restart.

Usage:
  session_manager.py --engine-port 18640 --listen-port 18660 \
                     --slot-dir /data/sessions --cold-dir /data/cold
"""
import argparse
import hashlib
import http.client
import json
import os
import shutil
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = None
LOCK = threading.Lock()          # serialises save/restore against the engine
STATE = {
    "current_key": None,         # conversation currently in the engine's slot
    "current_tokens": 0,
    "lru": [],                   # most-recent-first conversation keys
    "last_activity": time.time(),
    "stats": {"requests": 0, "saves": 0, "restores": 0, "restore_miss": 0,
              "skipped_hot": 0, "errors": 0, "bytes_in": 0, "bytes_out": 0},
}


def log(*a):
    print(f"[session-mgr] {time.strftime('%H:%M:%S')}", *a, flush=True)


# ---------------------------------------------------------------- conversation key
def conversation_key(body: dict):
    """Stable id for a conversation: the model plus its opening messages.

    Agents keep the system prompt and the first user turn stable for the whole
    run, so hashing the first two messages identifies the conversation across
    turns while staying identical on every turn.
    """
    model = str(body.get("model", ""))
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    # The opener of the conversation: any leading system/developer turns plus
    # the first real turn.  Later turns append to the list, so this prefix stays
    # byte-identical for the whole run -- unlike msgs[:2], which changes once an
    # assistant reply is inserted.
    opener = []
    for m in msgs:
        if not isinstance(m, dict):
            break
        role = m.get("role")
        if role in ("system", "developer"):
            opener.append(m)
            continue
        opener.append(m)
        break
    if not opener:
        return None
    try:
        blob = model + "\x00" + json.dumps(opener, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()[:16]


# ---------------------------------------------------------------- engine helpers
def engine_request(method, path, body=None, timeout=1800):
    conn = http.client.HTTPConnection("127.0.0.1", CFG.engine_port, timeout=timeout)
    try:
        headers = {"Authorization": "Bearer " + CFG.api_key}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        r = conn.getresponse()
        payload = r.read()
        return r.status, payload
    finally:
        conn.close()


def engine_slot_tokens():
    try:
        st, payload = engine_request("GET", "/slots", timeout=15)
        if st != 200:
            return None
        slots = json.loads(payload)
        if isinstance(slots, list) and slots:
            return int(slots[0].get("n_prompt_tokens") or 0)
    except Exception:
        return None
    return None


def slot_path(key):
    return os.path.join(CFG.slot_dir, f"{key}.bin")


def cold_path(key):
    return os.path.join(CFG.cold_dir, f"{key}.bin")


def find_file(key):
    """Return a restorable path for the conversation, pulling it back from the
    cold tier when it is not in the hot tier."""
    hot, cold = slot_path(key), cold_path(key)
    if os.path.exists(hot):
        return hot
    if os.path.exists(cold):
        try:
            if not os.path.exists(CFG.slot_dir):
                os.makedirs(CFG.slot_dir, exist_ok=True)
            free = shutil.disk_usage(CFG.slot_dir).free
            need = os.path.getsize(cold)
            if free < need + (256 << 20):
                return None                     # hot tier full: leave it cold
            shutil.copyfile(cold, hot)
            log("promoted from cold:", key)
            return hot
        except Exception as e:
            log("cold promote failed", key, type(e).__name__)
            return None
    return None


def do_save(key, tokens):
    st, payload = engine_request("POST", "/slots/0?action=save", {"filename": f"{key}.bin"})
    if st == 200:
        STATE["stats"]["saves"] += 1
        log(f"saved {key} ({tokens} tokens)")
        return True
    log("save refused", key, st, payload[:160])
    return False


def do_restore(key):
    st, payload = engine_request("POST", "/slots/0?action=restore", {"filename": f"{key}.bin"})
    if st == 200:
        STATE["stats"]["restores"] += 1
        log(f"restored {key}")
        return True
    log("restore refused", key, st, payload[:160])
    return False


# ---------------------------------------------------------------- session logic
def prepare(body: dict):
    """Make the engine's slot hold this conversation before the request runs."""
    if not CFG.enabled:
        return
    key = conversation_key(body)
    if not key:
        return
    with LOCK:
        STATE["stats"]["requests"] += 1
        lru = STATE["lru"]
        hot = key in lru[:CFG.hot_slots]
        if hot:
            STATE["stats"]["skipped_hot"] += 1
            lru.remove(key)
            lru.insert(0, key)
            # The engine switches to this conversation from its in-memory
            # cache when the request runs. Keep the saver label in sync.
            STATE["current_key"] = key
            return

        cur = STATE["current_key"]
        if cur and cur != key:
            tokens = engine_slot_tokens()
            if tokens and tokens >= CFG.min_save_tokens:
                do_save(cur, tokens)
                STATE["current_tokens"] = tokens
        path = find_file(key)
        if path:
            if do_restore(key):
                STATE["current_key"] = key
            else:
                STATE["stats"]["restore_miss"] += 1
                STATE["current_key"] = key
        else:
            STATE["stats"]["restore_miss"] += 1
            STATE["current_key"] = key
        lru.insert(0, key)
        del lru[CFG.hot_slots:]


def finish():
    """Record what the slot holds now, for the next switch or the idle saver."""
    try:
        tokens = engine_slot_tokens()
        if tokens:
            STATE["current_tokens"] = tokens
    except Exception:
        pass
    STATE["last_activity"] = time.time()


def idle_saver():
    """After a quiet spell, push the resident conversation out to the pool so a
    restart or another card can pick it up."""
    while True:
        time.sleep(20)
        try:
            if not CFG.enabled:
                continue
            idle = time.time() - STATE["last_activity"]
            if idle < CFG.idle_save_s:
                continue
            with LOCK:
                key = STATE["current_key"]
                if not key:
                    continue
                tokens = engine_slot_tokens()
                if tokens and tokens >= CFG.min_save_tokens:
                    if do_save(key, tokens):
                        log(f"idle-saved {key} after {idle:.0f}s")
                STATE["current_key"] = None
        except Exception as e:
            STATE["stats"]["errors"] += 1
            log("idle saver error", type(e).__name__)


def janitor():
    """Demote cold conversations from the RAM tier to the disk tier so the RAM
    tier keeps the working set."""
    while True:
        time.sleep(60)
        try:
            if not CFG.enabled or not CFG.cold_dir:
                continue
            if not os.path.isdir(CFG.slot_dir):
                continue
            budget = CFG.hot_budget_mib * (1 << 20)
            files = []
            total = 0
            for name in os.listdir(CFG.slot_dir):
                if not name.endswith(".bin"):
                    continue
                p = os.path.join(CFG.slot_dir, name)
                try:
                    stt = os.stat(p)
                except OSError:
                    continue
                files.append((stt.st_atime, stt.st_size, name, p))
                total += stt.st_size
            if total <= budget:
                continue
            files.sort()                       # oldest access first
            os.makedirs(CFG.cold_dir, exist_ok=True)
            for atime, size, name, p in files:
                if total <= budget:
                    break
                if name[:-4] == STATE["current_key"]:
                    continue                       # never move the live one
                dst = os.path.join(CFG.cold_dir, name)
                try:
                    shutil.move(p, dst)
                    total -= size
                    log(f"demoted {name[:-4]} ({(size>>20)} MiB) to cold")
                except Exception as e:
                    log("demote failed", name, type(e).__name__)
        except Exception as e:
            STATE["stats"]["errors"] += 1
            log("janitor error", type(e).__name__)


# ---------------------------------------------------------------- http front
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "strata-session-mgr"
    disable_nagle_algorithm = True          # SSE: never sit on a partial write

    def log_message(self, *a):
        pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/session-mgr/status", "/session-mgr/status"):
            with LOCK:
                st = dict(STATE["stats"])
                st.update(current_key=STATE["current_key"], lru=STATE["lru"][:8],
                          slot_dir=CFG.slot_dir, cold_dir=CFG.cold_dir,
                          hot_slots=CFG.hot_slots, enabled=CFG.enabled,
                          engine_port=CFG.engine_port)
            return self._send_json(200, st)
        self._proxy("GET", b"")

    def do_POST(self):
        raw = self._body()
        path = self.path.split("?")[0]
        if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            try:
                body = json.loads(raw)
                if isinstance(body, dict):
                    prepare(body)
            except Exception as e:
                STATE["stats"]["errors"] += 1
                log("prepare failed (forwarding anyway)", type(e).__name__)
        self._proxy("POST", raw)
        try:
            finish()
        except Exception:
            pass

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -------------------------------------------------- pass-through
    def _proxy(self, method, raw):
        conn = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", CFG.engine_port, timeout=1800)
            # Always talk to the engine with the engine's own key: callers hold
            # gateway keys, not engine keys, so passing theirs through would 401.
            headers = {"Authorization": "Bearer " + CFG.api_key,
                       "Content-Type": self.headers.get("Content-Type", "application/json")}
            for h in ("Accept", "Accept-Encoding", "User-Agent"):
                if self.headers.get(h):
                    headers[h] = self.headers[h]
            conn.request(method, self.path, body=raw if raw else None, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                self.send_header(k, v)
            if resp.getheader("Content-Length"):
                self.send_header("Content-Length", resp.getheader("Content-Length"))
                self.end_headers()
                self.wfile.write(resp.read())
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    # read1(): return as soon as *some* bytes are available.
                    # read(n) would block until n bytes accumulate, which turns
                    # a smooth SSE stream into 64 KiB bursts.
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            STATE["stats"]["bytes_out"] += 1
        except Exception as e:
            STATE["stats"]["errors"] += 1
            log("proxy error", type(e).__name__, str(e)[:120])
            try:
                self._send_json(502, {"error": {"message": f"upstream error: {type(e).__name__}",
                                                "type": "upstream_error"}})
            except Exception:
                pass
        finally:
            if conn:
                conn.close()


def main():
    global CFG
    p = argparse.ArgumentParser()
    p.add_argument("--engine-port", type=int, required=True)
    p.add_argument("--listen-port", type=int, required=True)
    p.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))
    p.add_argument("--slot-dir", default="/data/sessions")
    p.add_argument("--cold-dir", default="/data/cold")
    p.add_argument("--hot-slots", type=int, default=16)
    p.add_argument("--hot-budget-mib", type=int, default=81920)
    p.add_argument("--idle-save-s", type=int, default=600)
    p.add_argument("--min-save-tokens", type=int, default=2048)
    p.add_argument("--disable", action="store_true")
    CFG = p.parse_args()
    CFG.enabled = not CFG.disable
    for d in (CFG.slot_dir, CFG.cold_dir):
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass
    threading.Thread(target=idle_saver, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", CFG.listen_port), Handler)
    srv.daemon_threads = True
    log(f"listening on 127.0.0.1:{CFG.listen_port} -> engine 127.0.0.1:{CFG.engine_port} "
        f"enabled={CFG.enabled} hot_slots={CFG.hot_slots} slot_dir={CFG.slot_dir}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
