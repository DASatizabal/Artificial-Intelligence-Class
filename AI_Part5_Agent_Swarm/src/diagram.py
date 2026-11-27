"""Architecture diagram: six agents around one blackboard, with the Safety Supervisor in front of the actuator."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def architecture(path):
    fig, ax = plt.subplots(figsize=(13, 7)); ax.axis("off")
    box = lambda x, y, w, h, t, c, fs=8.5: (ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=c, ec="#333")),
                                            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs))
    box(0.36, 0.40, 0.28, 0.22, "BLACKBOARD (shared state)\njobs, bookings, slot owners, seats left,\nflood beliefs, removed doctors, kill-switch\n"
        "+ signed message bus -> decision_log.jsonl", "#fff4cc", 9)
    agents = [("Request Agent  (AI Part 3)\nintent + slots + Horn rules,\ninjection / time / restricted / ZIP checks", 0.02, 0.78),
              ("Perception Agent  (AI Part 2)\nsoftmax reads scans, 70% routing line,\nreferral -> job", 0.36, 0.80),
              ("Planner Agent  (AI Part 1)\nA* routes + CSP (MRV, forward checking):\nconflict-free doctor/day/hour slots", 0.70, 0.78),
              ("Risk Agent  (AI Part 4)\nBayes rule on noisy flood gauges,\nBayes net ER risk; threshold p* = 0.20", 0.70, 0.08),
              ("Defense Agent  (AI Part 4)\nprovider group walks out ->\nminimax emergency recruit + replan", 0.36, 0.06),
              ("Operator / attacker inputs\nmember texts, scans,\nkill-switch, spoofed messages", 0.02, 0.08)]
    for t, x, y in agents:
        box(x, y, 0.27, 0.14, t, "#d7ece9" if "Operator" not in t else "#eeeeee")
    box(0.02, 0.42, 0.27, 0.16, "Safety Supervisor\n8 invariants, veto before anything runs,\nkill-switch, human approval queue", "#f2d4d0", 9)
    box(0.70, 0.42, 0.27, 0.16, "Actuator\nbooks the appointment\n(only after Supervisor approval)", "#e6e0f0", 9)
    for a, b in [((0.29, 0.83), (0.36, 0.60)), ((0.495, 0.80), (0.495, 0.62)), ((0.70, 0.83), (0.64, 0.60)),
                 ((0.70, 0.18), (0.64, 0.42)), ((0.495, 0.20), (0.495, 0.40)), ((0.29, 0.18), (0.36, 0.42)),
                 ((0.36, 0.51), (0.29, 0.51))]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#333", lw=1.2))
    ax.annotate("", xy=(0.72, 0.42), xytext=(0.22, 0.42), arrowprops=dict(arrowstyle="->", color="#a33", lw=1.6,
                                                                          connectionstyle="arc3,rad=0.35"))
    ax.text(0.495, 0.30, "approved actions only", ha="center", fontsize=8.5, style="italic", color="#a33")
    ax.text(0.325, 0.535, "proposals", ha="center", fontsize=8, style="italic")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("AI Part 5: six agents share one blackboard; the Safety Supervisor stands between every decision and the actuator", fontsize=11)
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
