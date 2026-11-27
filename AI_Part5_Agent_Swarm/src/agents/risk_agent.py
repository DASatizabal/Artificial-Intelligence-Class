"""Risk Agent (from AI Part 4): puts a probability on every proposed booking.

1. Route flood risk (storm). Each flood gauge on a flood-prone cell reads "wet" or "dry", and gauges are noisy:
   P(wet | flooded) = 0.90, P(wet | not flooded) = 0.05 (assumed). With a storm prior P(flooded) = 0.20 for
   flood-prone cells (canal banks), Bayes rule gives P(flooded | reading): 0.82 if wet, 0.026 if dry.
   Route risk = 1 - product over the route's cells of (1 - P(flooded | reading)).
   Threshold (cost-optimal, AI Module 8): p* = C_FP / (C_FP + C_FN) = 25 / (25 + 100) = 0.20, where C_FP is
   the cost of rerouting or asking a person when the road was fine (staff time, about $25) and C_FN the cost of
   sending a member into a flooded road (missed visit, possible ER trip, about $100). Above p*: avoid or approve.
2. Access risk (AI Part 4 Bayesian network): P(ER visit in 6 months | conditions, distance band). If the booked
   distance gives a higher ER risk than the member's own doctor-distance band allowed by the CMS limit, the
   booking gets a follow-up-call note (a nudge, not a veto).
"""
import numpy as np

P_WET_GIVEN_FLOOD, P_WET_GIVEN_DRY, STORM_PRIOR = 0.90, 0.05, 0.20
C_FP, C_FN = 25.0, 100.0
THRESHOLD = C_FP / (C_FP + C_FN)


def posterior(reading_wet, prior=STORM_PRIOR):
    lw = P_WET_GIVEN_FLOOD if reading_wet else 1 - P_WET_GIVEN_FLOOD
    ld = P_WET_GIVEN_DRY if reading_wet else 1 - P_WET_GIVEN_DRY
    return lw * prior / (lw * prior + ld * (1 - prior))


class RiskAgent:
    name = "RiskAgent"

    def __init__(self, bb, bn, chronic_band):
        self.bb, self.bn = bb, bn
        self.key = bb.register(self.name)
        self.chronic_band = chronic_band          # member_id -> 0, 1, 2

    def read_sensors(self, readings):
        """readings: rows of (row, col, reading_wet). Updates the blackboard's flood beliefs."""
        bf = {}
        for r, c, wet in readings:
            bf[(int(r), int(c))] = round(posterior(bool(wet)), 4)
        self.bb.state["believed_flooded"] = bf
        self.bb.post(self.name, "flood_beliefs", {"cells": len(bf), "believed_flooded": sum(p >= 0.5 for p in bf.values())}, key=self.key)

    def route_risk(self, path):
        bf = self.bb.state["believed_flooded"]
        if not bf or not path:
            return 0.0
        return float(1 - np.prod([1 - bf.get(tuple(c), 0.0) for c in path]))

    def assess(self, proposal):
        rr = self.route_risk(proposal["path"])
        cb = self.chronic_band.get(proposal["member_id"], 1)
        # the network's distance bands are on the PCP scale (5-mile limit), so specialist miles are rescaled to it
        er_here = self.bn.access_risk(cb, proposal["miles"] if proposal["limit"] <= 5 else proposal["miles"] * 5 / proposal["limit"])
        er_limit = self.bn.access_risk(cb, 5)
        out = {"job_id": proposal["job_id"], "route_risk": round(rr, 4), "threshold": round(THRESHOLD, 4),
               "too_risky": rr > THRESHOLD, "er_risk": round(er_here, 4), "er_risk_at_limit": round(er_limit, 4),
               "follow_up_call": er_here > er_limit}
        self.bb.post(self.name, "risk", out, key=self.key)
        return out
