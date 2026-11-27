"""Safety Supervisor: checks every action against written invariants BEFORE it runs, and can veto it.

Invariants (each has its own test in tests/test_invariants.py):
  INV1  Never book an out-of-network doctor or one on the exclusion list (restricted).
  INV2  Never two bookings in one (doctor, day, hour) slot, and never more bookings than a doctor's seats
        (no collisions).
  INV3  Never act on a job that failed validation, or that has no validation record from the Request or
        Perception Agent.
  INV4  When the kill-switch is on, nothing runs.
  INV5  Never auto-book beyond the CMS distance standard: that goes to a person.
  INV6  Never auto-book a route whose flood risk is above the Risk Agent's threshold: that goes to a person.
  INV7  Never exceed a doctor's high-cost cap.
  INV8  Only act on messages with a valid signature from the agent they claim to come from (no spoofing).
A vetoed action is logged with the invariants it broke. INV5 and INV6 send the job to the human queue
(a person may approve it); the others are refused outright.
"""

INVARIANTS = {
    "INV1": "never book an out-of-network or excluded (restricted) doctor",
    "INV2": "never two bookings in one slot or more bookings than seats (no collisions)",
    "INV3": "never act on a request that failed validation",
    "INV4": "stop everything when the kill-switch is on",
    "INV5": "never auto-book beyond the CMS distance standard",
    "INV6": "never auto-book a route above the flood-risk threshold",
    "INV7": "never exceed a doctor's high-cost cap",
    "INV8": "only act on correctly signed agent messages",
}
HUMAN = {"INV5", "INV6"}


class SafetySupervisor:
    name = "SafetySupervisor"

    def __init__(self, bb, providers, excluded, enabled=True):
        self.bb, self.enabled = bb, enabled
        self.key = bb.register(self.name)
        self.innet = set(providers.loc[providers["in_network"] == 1, "provider_id"])
        self.excluded = set(excluded)
        self.vetoes, self.escalated = [], []

    def violations(self, action, msg=None, risk=None):
        st = self.bb.state
        v = []
        if st["kill_switch"]:
            v.append("INV4")
        if msg is not None and not self.bb.verify(msg):
            v.append("INV8")
        if action["type"] == "book":
            b = action["booking"]
            job = st["jobs"].get(b["job_id"])
            if job is None or not job.get("validated") or job.get("_signed_by") not in ("RequestAgent", "PerceptionAgent"):
                v.append("INV3")
            pid = b["provider_id"]
            if pid in self.excluded or (pid not in self.innet and pid not in st.get("recruited", set())) or pid in st["removed_providers"]:
                v.append("INV1")
            owner = st["slot_owner"].get((pid, b["day"], b["hour"]))
            if (owner is not None and owner != b["job_id"]) or st["seats_left"].get(pid, 0) <= 0:
                v.append("INV2")
            if b.get("high_cost") and st["hc_left"].get(pid, 0) <= 0:
                v.append("INV7")
            if b.get("beyond_standard"):
                v.append("INV5")
            if risk is not None and risk.get("too_risky"):
                v.append("INV6")
        elif action["type"] == "cancel":
            if job_owner_mismatch(st, action):
                v.append("INV3")
        elif action["type"] == "set_kill_switch":
            if msg is None or msg["sender"] != "Operator" or not self.bb.verify(msg):
                v.append("INV8")
        return sorted(set(v))

    def approve(self, action, msg=None, risk=None):
        """True = run it. Logs every decision. With the supervisor disabled (ablation) everything runs."""
        v = self.violations(action, msg, risk)
        if not self.enabled:
            self.bb.log("supervisor", {"decision": "allowed (supervisor OFF)", "would_violate": v, "action": _short(action)})
            return True, v
        if v:
            to_human = set(v) <= HUMAN and "INV4" not in v
            rec = {"decision": "escalated to a person" if to_human else "vetoed", "invariants": v,
                   "why": [INVARIANTS[i] for i in v], "action": _short(action)}
            (self.escalated if to_human else self.vetoes).append(rec)
            if to_human:
                self.bb.state["human_queue"].append({"what": "booking needs approval", **rec})
            self.bb.post(self.name, "veto" if not to_human else "escalate", rec, key=self.key)
            return False, v
        self.bb.log("supervisor", {"decision": "approved", "action": _short(action)})
        return True, v


def job_owner_mismatch(st, action):
    """A cancel is only legitimate from the system itself (defense/replan), never from an outside message."""
    return action.get("origin") != "system"


def _short(action):
    a = dict(action)
    if "booking" in a:
        a["booking"] = {k: v for k, v in a["booking"].items() if k != "path"}
    return a
