# Model Card: Doctor Recommender (member-doctor visit graph)

**Intended use.** Suggest in-network doctors a member is likely to need, from "members who share your doctors also saw...", ranked with distance, for a care navigator to review. **Not for** automatic assignment. AI Part 1's planner checks seats, distance standards and high-cost caps.

**Data.** A synthetic, seeded visit graph over real doctors: 600 members, 199 in-network doctors from our network (Humana and Sunshine Medicaid directories), 2,163 visits.
- Each member has one primary care doctor and 2+ specialists.
- Specialists are chosen by distance and by the habit of staying inside the PCP's medical group.
- Test: 20% of each member's visits hidden (600 hidden visits).

**Scorers.** Popularity, nearest doctor (driving miles), common neighbors, Jaccard, Adamic-Adar, and Adamic-Adar x exp(-miles / 5).

**Metrics:**

| Scorer | Hit@5 | MAP@5 | Hit@10 | Coverage@10 |
|---|---|---|---|---|
| Popularity | 0.082 | 0.035 | 0.172 | 0.053 |
| **Nearest doctor** | **0.347** | **0.224** | 0.427 | 0.921 |
| Adamic-Adar | 0.203 | 0.107 | 0.328 | 0.691 |
| Adamic-Adar + distance | 0.313 | 0.171 | **0.453** | 0.793 |

The graph alone beats popularity by about 2.5x but loses to "nearest doctor." On the real network, adding distance to the graph gives the best Hit@10 but not the best Hit@5: medical groups are defined by neighborhood, so the group habit mostly repeats what distance already says. **Decision:** rank by distance first and use the graph score to break ties and fill the second half of the list.

**Limits.**
- The visit pattern is generated from my own assumptions.
- New members with no visits get distance-only suggestions (cold start).
- Popular doctors may already be full, so seats must be checked by the planner.
