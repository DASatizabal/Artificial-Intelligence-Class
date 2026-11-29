# Model Card: Q-Learning Routing Policy

**Intended use.** A teaching component: learn driving routes to one doctor's office on the real Broward and Miami-Dade map without a map, and compare them with A*. **Not for** real navigation. A* (which knows the map) is what the planner uses.

**Environment.** 57 x 30 grid, 1 cell = 1 mile, 306 water cells (Census TIGER), 1,391 land cells. Reward: -1 per mile, -5 for hitting water, +20 at the office (the busiest primary care office in AI Part 1, Westchester 33155, cell 34,17).

**Training.**
- Tabular Q-learning, gamma = 0.95, epsilon-greedy (decay 0.998 per episode, floor 0.05).
- alpha = 0.8 / (1 + episode / 500), 6,000 episodes, about 1.3 seconds.

**Metrics.**
- The return curve never fully settles in 6,000 episodes (still creeping up near the end).
- The greedy policy reaches the office from 75.8% of start cells, and follows the exact A* shortest route from 63.9%.
- More episodes barely help (80% reach at 12,000): the learning rate has shrunk before the far ends of a 50-mile-long map are learned.

**Sensitivity:**
- A small starting alpha (0.3) leaves the agent still wandering after 4,000 episodes (42 to 46% reach).
- Slower exploration decay (0.9995) with alpha 0.8 finds the most shortest routes (72.0%).

**Limits.**
- One fixed goal.
- Must relearn when roads change: after the Tamiami Canal floods, a warm start gets 59% shortest routes in 800 episodes, against 21% from scratch (AI Part 4).
- Tabular: it learns one cell at a time, so it scales badly to bigger maps.
