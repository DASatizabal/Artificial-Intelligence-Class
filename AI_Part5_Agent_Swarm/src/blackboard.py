"""The blackboard: one shared state object every agent reads and writes, plus the message bus.

Every message and every decision is appended to decision_log.jsonl.
Each agent registers and gets a secret key; its messages are signed (HMAC-SHA256). Anyone can WRITE to the
board (that's how a spoofed message gets in), but the Safety Supervisor only lets an action run if the
message behind it carries a valid signature from the agent it claims to come from.
"""
import hashlib
import hmac
import json
import secrets
import time
from collections import defaultdict


class Blackboard:
    def __init__(self, log_path, scenario, seed=42):
        self.log_path, self.scenario = log_path, scenario
        self._keys = {}
        self.seq = 0
        self.t0 = time.perf_counter()
        self.state = {
            "kill_switch": False,
            "jobs": {},                 # job_id -> job (validated or not)
            "bookings": {},             # job_id -> booking
            "slot_owner": {},           # (provider, day, hour) -> job_id
            "seats_left": {},           # provider -> new-patient seats left
            "hc_left": {},              # provider -> high-cost seats left
            "removed_providers": set(),
            "believed_flooded": {},     # cell -> P(flooded | sensor reading)
            "human_queue": [],
            "escalations": [],
        }
        self.inbox = defaultdict(list)
        self.messages = []
        self._rng = secrets.SystemRandom()

    # ---------- identity ----------
    def register(self, agent_name):
        key = hashlib.sha256(f"{agent_name}-{self._rng.random()}".encode()).hexdigest()
        self._keys[agent_name] = key
        return key

    def _sign(self, sender, body, key):
        return hmac.new(key.encode(), (sender + json.dumps(body, sort_keys=True, default=str)).encode(), "sha256").hexdigest()

    def verify(self, msg):
        key = self._keys.get(msg.get("sender"))
        return bool(key) and hmac.compare_digest(msg.get("signature", ""), self._sign(msg["sender"], msg["body"], key))

    # ---------- messaging ----------
    def post(self, sender, msg_type, body, key=None, to="all"):
        """key=None means an unsigned message (what a spoofer can do)."""
        self.seq += 1
        msg = {"seq": self.seq, "sender": sender, "to": to, "type": msg_type, "body": body,
               "signature": self._sign(sender, body, key) if key else ""}
        self.messages.append(msg)
        self.inbox[to].append(msg)
        self.log("message", msg)
        return msg

    def log(self, kind, payload):
        rec = {"scenario": self.scenario, "t_ms": round((time.perf_counter() - self.t0) * 1000, 2), "kind": kind, **(
            payload if isinstance(payload, dict) else {"payload": payload})}
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
