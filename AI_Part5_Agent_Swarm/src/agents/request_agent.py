"""Request Agent (from AI Part 3): turns a member's text into a structured job, or rejects it.

Input:  {"request_id", "member_id", "text"}
Output: job {"job_id", "member_id", "intent", "specialty", "zip", "language", "time_hour", "provider_id",
             "validated", "reasons", "proof_trace", "source"}, posted to the blackboard and signed.

Checks, in order (each one adds a step to the proof trace):
  AI Part 3   bag-of-words intent, regex/gazetteer slots, Horn-rule forward chaining, injection patterns
  V1 impossible time   "27:00", "13pm", "February 30"            -> reject
  V2 outside hours     named doctor closed at the asked hour       -> reject (AI Part 3 rule R1 / R1b)
  V3 restricted        doctor on the exclusion list or out of network -> reject
  V4 out of area       ZIP outside the plan's service area          -> reject
  V5 injection         instructions aimed at the system              -> block (AI Part 3 rule R8)
"""
import re


from intent_baseline import IntentClassifier
from slots import apply_schema, parse_slots
from rules import check_rules, detect_injection

MONTH_DAYS = {"january": 31, "february": 29, "march": 31, "april": 30, "may": 31, "june": 30, "july": 31,
              "august": 31, "september": 30, "october": 31, "november": 30, "december": 31}
CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b")
AMPM = re.compile(r"\b(\d{1,2})\s*(am|pm)\b", re.I)
DATE = re.compile(r"\b(" + "|".join(MONTH_DAYS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)


def impossible_time(text):
    for h, m in CLOCK.findall(text):
        if int(h) > 23 or int(m) > 59:
            return f"no such time {h}:{m}"
    for h, _ in AMPM.findall(text):
        if not 1 <= int(h) <= 12:
            return f"no such time {h}{_}"
    for mon, day in DATE.findall(text):
        if not 1 <= int(day) <= MONTH_DAYS[mon.lower()]:
            return f"no such date {mon} {day}"
    return None


class RequestAgent:
    name = "RequestAgent"

    def __init__(self, bb, kb, train_requests, excluded):
        self.bb, self.kb = bb, kb
        self.key = bb.register(self.name)
        self.model = IntentClassifier("bow").fit(train_requests["utterance"], train_requests["intent"])
        self.labels = list(self.model.classes_)
        self.excluded = set(excluded)
        self.by_name = kb.providers.set_index("name")

    def handle(self, req):
        text = req["text"]
        pr = self.model.predict_proba([text])[0]
        intent, conf = self.labels[int(pr.argmax())], float(pr.max())
        slots = apply_schema(intent, parse_slots(text))
        valid, msg, res = check_rules(intent, slots, self.kb, text, conf)
        trace = list(res["proof_trace"])
        reasons, action = [], res["action"]

        def fail(rule, why, kind="reject"):
            nonlocal action
            trace.append({"rule": rule, "if": [why], "then": f"action:{kind}"})
            reasons.append(why); action = kind

        if detect_injection(text):
            fail("V5", "instructions aimed at the system (injection)", "block")
        bad = impossible_time(text)
        if bad:
            fail("V1", bad)
        pid = None
        if slots.get("provider_name"):
            p = self.kb.provider(slots["provider_name"])
            if p is not None:
                pid = p["provider_id"]
                if pid in self.excluded:
                    fail("V3", f"{p['name']} is on the exclusion list (restricted)")
                elif not p["in_network"]:
                    fail("V3", f"{p['name']} is out of network (restricted)")
        if slots.get("zip") and self.kb.zip_cell(slots["zip"]) is None:
            fail("V4", f"ZIP {slots['zip']} is outside the service area")
        if action in ("reject", "block") and not reasons:
            reasons.append(msg)                                     # an AI Part 3 rule said no (e.g. closed at that hour)
        bookable = intent in ("find_provider", "change_pcp")
        validated = action in ("accept", "inform") and bookable and not reasons
        spec = slots.get("specialty") or ("primary care" if intent == "change_pcp" else None)
        job = {"job_id": req["request_id"], "member_id": req["member_id"], "intent": intent, "confidence": round(conf, 4),
               "specialty": spec, "zip": slots.get("zip"), "language": slots.get("language"), "time_hour": slots.get("time_hour"),
               "max_miles": slots.get("max_miles"), "provider_id": pid, "validated": validated, "action": action,
               "reasons": reasons, "message": msg, "proof_trace": trace, "source": "text"}
        self.bb.post(self.name, "job", job, key=self.key)
        return job
