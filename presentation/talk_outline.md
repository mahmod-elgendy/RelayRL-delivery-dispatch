# Talk outline (15 minutes)

## 1. RelayRL: when should a rider take a second order? (30 s)
- Scientist Track
- Dynamic order batching for food delivery, 6th of October City
- Team 27 (RelayRL): Mahmoud Elgendy (202201483)

## 2. The problem and its domain (45 s)
- Orders arrive at random and food is ready at different times
- A second order can save riding time, or make both customers late
- Each choice changes what riders can do later

## 3. Research question and why RL (45 s)
- Can RL learn when to batch, lowering cost and lateness versus dispatch rules?
- Sequential decisions under uncertainty
- Shortest paths are computed, not learned

## 4. System architecture (30 s)


## 5. Study area and data (45 s)
- Al-Hosary Square, about 2 km radius
- Real OpenStreetMap roads (ODbL): 1607 nodes, 3380 edges
- Orders, deadlines, preparation and traffic are generated
- No Talabat data, no courier GPS

## 6. MDP formulation (75 s)
- Decision point: an order arrives and a busy candidate exists
- State: 24 normalised features
- Actions: 0 do not batch, 1 batch
- Cost J = fleet min + 0.5 km + 2 late min + 30 unserved
- Training reward also charges committed route cost
- Omitted: most of the fleet, future orders, travel noise

## 7. Environment (45 s)
- Custom discrete-event Gymnasium environment
- 6 riders, capacity 2, 2 h of orders, 3 h horizon
- Expected orders: 30 / 45 / 60
- Same seed gives every policy the same scenario
- 34 tests; zero capacity or precedence violations

## 8. The trained agent (60 s)
- DQN, MLP 128-128, gamma 0.9, 150,000 steps, 5 seeds
- Model chosen on validation seeds, never on test seeds

## 9. Ablations (validation, one seed each) (60 s)
- Committed-cost reward reached a lower cost in half the steps
- Gaps between settings within one reward type can be noise

## 10. Seeds and variance (45 s)
- Test cost across five trained models: 2448 to 2490
- Tuned greedy on the same scenarios: 2345
- Confidence intervals cover scenario variation; seeds show training variation

## 11. Baselines without RL (45 s)
- No batching: nearest idle rider, else queue
- Greedy: batch if added time <= 15 min and lateness <= 60 min
- Greedy thresholds tuned on validation seeds
- References: always batch, myopic cost, fleet-aware greedy

## 12. Results: 100 unseen scenarios per level (75 s)
- Overall against tuned greedy: higher cost for DQN (102.8 [72.0, 133.7])

## 13. Where it works and where it fails (60 s)
- DQN batches less than greedy (low, medium, high): 6 vs 9, 6 vs 12, 6 vs 14

## 14. Conclusion, limits and mentor (30 s)
- RL beats never batching; a tuned rule is better under heavy load
- Limits: invented demand and traffic; yes/no action only
- Mentor, Dr. Yousry AbdulAzeem: "I think the results and calculations are acceptable from my point of view."

## 15. Live demo: run the container (210 s)
- Dispatch Control Center: one batching decision
- Episode Replay: animation
- Research & Results
