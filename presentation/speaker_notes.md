# Speaker notes

## 1. RelayRL: when should a rider take a second order? (30 s)
State the track first. One sentence: we test whether RL can learn when batching is worth it.

## 2. The problem and its domain (45 s)
Give one concrete example of a good batch and a bad one.

## 3. Research question and why RL (45 s)
The fair comparison is a tuned rule, not only no batching.

## 4. System architecture (30 s)
Follow the panels in order: data, decision loop, training, evaluation, dashboard. Do not read every box.

## 5. Study area and data (45 s)
Only the roads are real. Speeds and traffic multipliers are assumptions.

## 6. MDP formulation (75 s)
Explain why the state is only approximately Markov.

## 7. Environment (45 s)
The candidate rider and ordinary dispatch are fixed heuristics.

## 8. The trained agent (60 s)
Point at the learning curves and where they flatten.

## 9. Ablations (validation, one seed each) (60 s)
Lower is better. Say that each row is a single training seed.

## 10. Seeds and variance (45 s)
The spread between seeds is small compared with the gap to greedy.

## 11. Baselines without RL (45 s)
Always batching is far worse, so choosing when to batch matters.

## 12. Results: 100 unseen scenarios per level (75 s)
Negative differences favour DQN. Say plainly that greedy wins overall.

## 13. Where it works and where it fails (60 s)
Works with light load and spare riders. Fails under peak traffic, fewer riders, tight deadlines and spikes. The reason is a hypothesis: it has not been tested.

## 14. Conclusion, limits and mentor (30 s)
Read the mentor comment as written; do not claim he validated each assumption.

## 15. Live demo: run the container (210 s)
Seed 20000, medium demand. Open a BATCH decision, switch map views, press Compare strategies, then play 30 minutes of animation.
