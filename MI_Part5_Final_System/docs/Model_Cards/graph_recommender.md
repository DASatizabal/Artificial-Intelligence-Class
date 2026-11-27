# Model Card: Doctor Recommender (member-doctor visit graph)

**Intended use.** Suggest in-network doctors a member is likely to need, from "members who share your doctors also saw...", ranked with distance, for a care navigator to review. **Not for** automatic assignment. AI Part 1's planner checks seats, distance standards and high-cost caps.

**Data.** A synthetic, seeded visit graph: 600 members, 96 in-network doctors, 2,163 visits.
- Each member has one primary care doctor and 2+ specialists.
- Specialists are chosen by distance and by the habit of staying inside the PCP's medical group.
- Test: 20% of each member's visits hidden (600 hidden visits).

**Scorers.** Popularity, nearest doctor (driving miles), common neighbors, Jaccard, Adamic-Adar, and Adamic-Adar x exp(-miles / 5).

**Metrics:**

| Scorer | Hit@5 | MAP@5 | Hit@10 | Coverage@10 |
|---|---|---|---|---|
| Popularity | 0.123 | 0.067 | 0.212 | 0.144 |
| Nearest doctor | 0.462 | **0.273** | 0.625 | 0.990 |
| Adamic-Adar | 0.355 | 0.187 | 0.497 | 0.918 |
| **Adamic-Adar + distance** | **0.477** | 0.264 | **0.653** | 0.969 |

The graph alone beats popularity by about 3x but loses to "nearest doctor." Combining the two gives the best Hit@5 and Hit@10. MAP@5 stays a little below the nearest-doctor rule.

**Limits.**
- The visit pattern is generated from my own assumptions.
- New members with no visits get distance-only suggestions (cold start).
- Popular doctors may already be full, so seats must be checked by the planner.
