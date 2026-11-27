# Model Card: Q-Learning Routing Policy

**Intended use.** A teaching component: learn driving routes to one doctor's office on the county grid without a map, and compare them with A*. **Not for** real navigation. A* (which knows the map) is what the planner uses.

**Environment.** 40 x 30 grid, 1 cell = 1 mile, 318 blocked cells. Reward: -1 per mile, -5 for hitting a blocked cell, +20 at the office (Dr. Rios, cell 32,12).

**Training.**
- Tabular Q-learning, gamma = 0.95, epsilon-greedy (decay 0.998 per episode, floor 0.05).
- alpha = 0.8 / (1 + episode / 500), 6,000 episodes, about 1 second.

**Metrics.**
- Converges around episode 750.
- The greedy policy reaches the office from 90.7% of start cells, and follows the exact A* shortest route from 83.7%.

**Sensitivity:**
- A small starting alpha (0.3) leaves the agent still wandering after 4,000 episodes (65 to 74% reach).
- Slower exploration decay (0.9995) converges later (1,624 episodes) but finds the most shortest routes (90.7%).

**Limits.**
- One fixed goal.
- Must relearn when roads change: after a flood, a warm start gets 64% shortest routes in 800 episodes, against 13% from scratch (AI Part 4).
