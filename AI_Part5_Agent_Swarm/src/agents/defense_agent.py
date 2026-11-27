"""Defense Agent (from AI Part 4): handles the adversary that blocks access, a provider group walking out.

When a group leaves mid-run, every doctor in it is removed and their bookings are cancelled. The agent then
asks AI Part 4's minimax stress game for the best emergency recruit GIVEN that this group left (MAX's reply
in the game tree, chosen to keep the most members seatable inside the CMS standard), adds that doctor to the
network with up to 20 new-patient seats, and hands the cancelled jobs back to the Planner to replan.
"""
from stress_game import StressGame


class DefenseAgent:
    name = "DefenseAgent"

    def __init__(self, bb, kb, members, slots):
        self.bb, self.kb, self.members, self.slots = bb, kb, members, slots
        self.key = bb.register(self.name)
        self._game = None

    def game(self):
        if self._game is None:
            self._game = StressGame(self.kb, self.members, self.slots)
        return self._game

    def on_group_exit(self, group, planner):
        st = self.bb.state
        prov = self.kb.providers.merge(self.slots, on="provider_id")
        gone = set(prov.loc[prov["group"] == group, "provider_id"])
        st["removed_providers"] |= gone
        cancelled = [jid for jid, b in st["bookings"].items() if b["provider_id"] in gone]
        for jid in cancelled:
            b = st["bookings"].pop(jid)
            st["slot_owner"].pop((b["provider_id"], b["day"], b["hour"]), None)
        G = self.game()
        # MAX's reply after this exit: the recruit with the best score (no first recruit, like a surprise exit)
        best = max(G.recruits, key=lambda r: (G.value((r,), group), r))
        gain = G.value((best,), group) - G.value((), group)
        row = prov.set_index("provider_id").loc[best]
        seats = int(G.slots[best]); cap = int(G.cap[best])
        st["seats_left"][best] = seats; st["hc_left"][best] = cap
        st.setdefault("recruited", set()).add(best)                 # emergency contract signed: now in network
        planner.add_provider({**row.to_dict(), "provider_id": best, "in_network": 1})
        self.bb.post(self.name, "defense", {"group_exited": group, "doctors_removed": len(gone), "bookings_cancelled": len(cancelled),
                                            "emergency_recruit": best, "recruit_specialty": row["specialty"], "seats": seats,
                                            "members_seatable_gain": gain, "method": "minimax reply (AI Part 4 stress game)"}, key=self.key)
        return cancelled, best
