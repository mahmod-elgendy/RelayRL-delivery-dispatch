# RelayRL: Adaptive Dynamic Order Batching for Last-Mile Food Delivery in 6th of October City

Team 27 (RelayRL): Mahmoud Elgendy (ID 202201483). Scientist Track. Mentor: Dr. Yousry AbdulAzeem.

**Mentor comment** (email, 26 December 2026): "I think the results and calculations are acceptable from my point of view."

> Road data in this build: **real OpenStreetMap roads (ODbL)**. All orders, preparation times, deadlines and traffic are generated.

## 1. Abstract
We study whether a DQN agent can learn when a busy rider should accept a second food order before finishing the current
delivery. In a discrete-event simulator with 6 riders and three demand levels, we compare it with
no batching and a tuned greedy rule on 100 held-out scenarios per level. Pooled over demand levels, DQN
operating cost compared against no batching: lower cost (-235.1 [-264.3, -205.9]); against greedy batching: higher cost (102.8 [72.0, 133.7]); against fleet-aware greedy (ref.): higher cost (143.9 [110.9, 177.0]). Differences are DQN minus baseline, so negative favours DQN. Against a tuned greedy rule, DQN was clearly cheaper only at low demand and clearly more expensive at medium, high demand. Pooled over all levels, the tuned greedy rule is the better policy.

## 2. Problem definition
Orders arrive at random times. For each new order the dispatcher may divert a busy rider to collect it before the
package already assigned to that rider is delivered. This can save fleet time and can make both customers late.

### System overview
![System architecture](../docs/architecture.png)

## 3. Application domain
On-demand food delivery, studied purely in simulation. There is no link to Talabat or any courier system.

## 4. Research question
Can a reinforcement-learning agent learn when to accept an additional order, reducing operating cost and late
deliveries compared with traditional dispatch heuristics?

## 5. Why RL is appropriate
A batching choice changes rider positions, workloads and availability, which changes what can be done with later,
unknown orders. That is a sequential decision under uncertainty. Shortest paths are not learned; Dijkstra solves them.

## 6. Related work
Ulmer et al. [1] study restaurant meal delivery with deadlines and random ready times using anticipatory assignment.
Jahanshahi et al. [2] apply deep RL to courier assignment for meal delivery. Hildebrandt et al. [3] review the
opportunities for RL in stochastic dynamic routing; Zhou et al. [4] and Zong et al. [5] apply RL to dynamic routing
and cooperative pickup and delivery. We use standard DQN [6] and claim no new algorithm.

## 7. Study area
Central residential districts of 6th of October City, centred on Al-Hosary Square (29.97256,
30.94398), radius about 2 km. Not Greater Cairo.

## 8. Data sources and limitations
Network in this build: real OpenStreetMap roads (ODbL); 1607 nodes, 3380 directed edges, built 2026-12-25.
Road geometry and classes come from OpenStreetMap via OSMnx [7]; map completeness was not audited.
Restaurant, customer and rider locations are sampled network nodes. No courier traces or order records were used.

## 9. Simulation assumptions
- Poisson arrivals over 120 min with expected counts {'low': 30, 'medium': 45, 'high': 60}.
- Preparation time uniform [6, 16] min; deadline = ready time + free-flow direct time + uniform [8, 15] min.
- Service 2.0 min at pickup and 2.0 min at drop-off; capacity 2.
- Traffic multiplier {'normal': 1.0, 'peak': 1.4}; "mixed" applies the peak value during minutes [40, 90].
- Each pickup and delivery leg has a mean-one lognormal factor (sigma 0.2), drawn per order before the episode.
- Shift ends at 180 min; orders not delivered by then are unserved. Queued orders are served earliest-deadline first.
- Riders wait where they finished; no repositioning, cancellations, breaks or refusals.

These are modelling choices, not measured Cairo or Talabat statistics.

## 10. MDP formulation
- **Decision epoch**: an order arrival for which a feasible busy-rider candidate exists.
- **State**: 24 normalised features clipped to [-1, 1]: direct_trip, new_slack_batch, new_slack_alternative, cand_x, cand_y, existing_picked_up, existing_slack_now, existing_slack_batch, current_route_min, to_restaurant, restaurant_to_existing_dest, existing_dest_to_new_customer, added_route_min, added_km, batch_late_min, alternative_route_min, alternative_late_min, idle_share, busy_share, pending, time, demand, traffic_excess, prep_remaining.
- **Action**: 0 = do not batch (nearest idle rider, otherwise queue); 1 = accept (pickup inserted before the existing drop-off, new drop-off last).
- **Candidate**: among riders carrying or heading to exactly one order, the one whose batch route adds the least expected time. A rider already handing over a delivery is excluded.
- **Transition**: the simulator advances through pickups, deliveries, queue assignments and arrivals.
- **Termination**: all work finished after the last arrival, or the horizon.
- **Omitted from the state (Markov approximation)**: other riders' positions and routes beyond the candidate and nearest-idle summaries, the identity of queued orders, future arrivals and realised travel noise. The problem is therefore partially observed.

## 11. Routing engine
Time-optimal Dijkstra paths (SciPy) on the saved network, from every road node to every service location, so a rider
can be diverted at the next node. A location-to-location time and distance matrix is saved in `data/travel_matrix.json`.
Nothing is queried online at run time.

## 12. DQN methodology
Stable-Baselines3 DQN [8] on PyTorch, CPU, MLP [128, 128], learning rate 0.0001, gamma 0.9,
replay 30000, batch 64, target update every 1000 steps,
epsilon to 0.05 over 35% of 150000 steps. Training mixes the three
demand levels on scenario seeds from 1000000. Seeds [0, 1, 2, 3, 4] were trained; checkpoints and the
deployed model (seed 4) were chosen on 60 validation seeds per level.
The environment follows the Gymnasium API [9].

## 13. Reward design
J = 1.0·fleet-minutes + 0.5·fleet-km + 2.0·late-minutes + 30.0·unserved.
One cost unit is one rider-minute. A kilometre is weighted as half a minute, a late minute counts double because it
affects a customer, and an unserved order costs as much as 30 rider-minutes on top of its accumulated lateness. These
weights are our own judgement calls; no weight-sensitivity study was run. Nothing rewards batching itself.

The environment's default reward is r = −(J_next − J_current). A decision's cost arrives many steps later, so training
uses r = −(Ĵ_next − Ĵ_current), where Ĵ adds the expected, noise-free cost of routes and queued orders already committed.
Undiscounted rewards still sum to −J exactly (tested). With gamma < 1 this is not the policy-invariant shaping of
Ng et al. [10], so it can change which policy is optimal. All reported costs are the true J.

Hyper-parameter and reward ablation (validation scenarios only; gamma 0.98 was the original plan):

| Variant (training seed 0 unless named) | Timesteps | Best validation J | Final validation J |
|---|---|---|---|
| realized_g0.98 | 300000 | 2644.9 | 2819.6 |
| realized_g0.90 | 300000 | 2500.8 | 2515.7 |
| realized_g0.98_large | 300000 | 2704.4 | 3052.6 |
| realized_g0.90_large | 300000 | 2525.0 | 2676.5 |
| committed_g0.98 | 150000 | 2412.6 | 2478.3 |
| committed_g0.90 | 150000 | 2430.9 | 2468.0 |
| committed_g0.98_large | 150000 | 2460.0 | 2539.7 |
| committed_g0.90_large | 150000 | 2420.4 | 2420.4 |

On this network the best variant trained on the plain reward reached validation J 2501 (300,000 steps) and the best committed-cost variant 2413 (150,000 steps). Each variant is a single training seed, so small gaps between settings, including gamma 0.90 against 0.98 under the committed-cost reward, are not evidence of a difference.
The reward mode and gamma were first chosen on a synthetic development grid and kept when the map was replaced.

## 14. Baseline methods
- **No batching**: never insert a second order.
- **Greedy**: accept if added route time ≤ 15 min and neither order is projected more than 60 min late. Grid-tuned on validation seeds. The chosen lateness limit is the largest value in the grid, so it hardly restricts the rule.
- **References**: always batch; a myopic rule comparing the estimated one-step cost of both options; and a fleet-aware greedy rule with separate thresholds when a rider is idle (8 min) or none is (15 min).

## 15. Experimental setup
Test seeds 20000–20099, disjoint from training and validation. For a given seed every policy
gets the same orders, fleet starts and per-order travel noise. We report means, standard deviations, 95% t intervals,
paired differences, paired t and Wilcoxon tests. No multiple-comparison correction is applied.

Disclosure: an earlier version of this study ran on a synthetic grid. There, a first test run used a narrower greedy
grid; the grid was then widened, a fleet-aware reference added and the test set re-run. Those settings were fixed
before the results below were produced on the OpenStreetMap network.

## 16. Results
### Low demand (mean ± standard deviation, n = 100)

| Policy | Cost J | On-time | Mean min | P90 min | Fleet km | Fleet min | Late min | Unserved | Batches | Violations |
|---|---|---|---|---|---|---|---|---|---|---|
| No batching | 919 ± 334 | 68.6% ± 18.9% | 27.6 ± 4.2 | 37.0 ± 7.4 | 193 ± 40 | 664 ± 98 | 79 ± 121 | 0.00 ± 0.00 | 0.0 ± 0.0 | 0 ± 0 |
| Greedy batching | 895 ± 281 | 56.4% ± 13.6% | 29.5 ± 3.0 | 39.6 ± 5.5 | 165 ± 34 | 608 ± 95 | 102 ± 96 | 0.00 ± 0.00 | 8.5 ± 2.4 | 0 ± 0 |
| DQN | 843 ± 280 | 65.6% ± 15.1% | 28.1 ± 3.2 | 37.3 ± 5.9 | 170 ± 36 | 619 ± 97 | 70 ± 93 | 0.00 ± 0.00 | 6.1 ± 1.9 | 0 ± 0 |
| Always batch (ref.) | 1662 ± 558 | 19.3% ± 7.0% | 42.9 ± 4.6 | 62.0 ± 10.5 | 195 ± 39 | 669 ± 110 | 447 ± 220 | 0.05 ± 0.33 | 17.9 ± 2.8 | 0 ± 0 |
| Myopic cost rule (ref.) | 845 ± 286 | 61.2% ± 15.0% | 28.6 ± 3.3 | 37.8 ± 6.1 | 166 ± 33 | 611 ± 94 | 76 ± 100 | 0.00 ± 0.00 | 7.8 ± 2.8 | 0 ± 0 |
| Fleet-aware greedy (ref.) | 880 ± 254 | 65.6% ± 15.9% | 28.0 ± 3.2 | 37.6 ± 6.1 | 173 ± 33 | 634 ± 87 | 80 ± 86 | 0.00 ± 0.00 | 5.7 ± 2.8 | 0 ± 0 |

### Medium demand (mean ± standard deviation, n = 100)

| Policy | Cost J | On-time | Mean min | P90 min | Fleet km | Fleet min | Late min | Unserved | Batches | Violations |
|---|---|---|---|---|---|---|---|---|---|---|
| No batching | 2321 ± 1034 | 30.6% ± 15.4% | 39.6 ± 7.9 | 56.4 ± 12.2 | 290 ± 41 | 905 ± 96 | 615 ± 435 | 1.38 ± 2.79 | 0.0 ± 0.0 | 0 ± 0 |
| Greedy batching | 2008 ± 863 | 32.4% ± 14.7% | 38.0 ± 6.6 | 55.0 ± 12.6 | 256 ± 42 | 846 ± 101 | 509 ± 361 | 0.54 ± 1.61 | 11.9 ± 2.3 | 0 ± 0 |
| DQN | 2064 ± 958 | 33.7% ± 16.4% | 38.0 ± 7.4 | 53.8 ± 12.3 | 268 ± 43 | 867 ± 103 | 518 ± 399 | 0.90 ± 2.23 | 6.3 ± 2.3 | 0 ± 0 |
| Always batch (ref.) | 3715 ± 1215 | 12.7% ± 4.5% | 54.4 ± 6.2 | 89.7 ± 18.1 | 281 ± 31 | 920 ± 84 | 1274 ± 509 | 3.55 ± 4.37 | 22.8 ± 2.2 | 0 ± 0 |
| Myopic cost rule (ref.) | 2174 ± 1119 | 34.6% ± 14.9% | 39.1 ± 8.5 | 60.4 ± 19.7 | 253 ± 42 | 854 ± 111 | 583 ± 475 | 0.95 ± 2.34 | 15.3 ± 4.5 | 0 ± 0 |
| Fleet-aware greedy (ref.) | 1965 ± 842 | 36.2% ± 15.0% | 37.0 ± 6.4 | 54.3 ± 12.4 | 261 ± 41 | 860 ± 97 | 478 ± 350 | 0.61 ± 1.83 | 10.6 ± 2.4 | 0 ± 0 |

### High demand (mean ± standard deviation, n = 100)

| Policy | Cost J | On-time | Mean min | P90 min | Fleet km | Fleet min | Late min | Unserved | Batches | Violations |
|---|---|---|---|---|---|---|---|---|---|---|
| No batching | 4809 ± 1495 | 17.6% ± 6.2% | 51.9 ± 7.4 | 76.9 ± 11.7 | 338 ± 20 | 1024 ± 44 | 1654 ± 645 | 10.26 ± 6.40 | 0.0 ± 0.0 | 0 ± 0 |
| Greedy batching | 4132 ± 1390 | 20.3% ± 6.4% | 48.5 ± 6.7 | 76.8 ± 13.8 | 315 ± 25 | 996 ± 58 | 1387 ± 596 | 6.81 ± 5.49 | 14.3 ± 2.2 | 0 ± 0 |
| DQN | 4436 ± 1487 | 19.2% ± 6.2% | 50.0 ± 7.2 | 74.8 ± 12.6 | 326 ± 23 | 1008 ± 52 | 1502 ± 638 | 8.68 ± 6.10 | 5.5 ± 1.8 | 0 ± 0 |
| Always batch (ref.) | 6404 ± 1489 | 10.5% ± 3.6% | 62.1 ± 4.4 | 113.4 ± 13.3 | 309 ± 16 | 1003 ± 35 | 2406 ± 642 | 14.45 ± 6.67 | 24.8 ± 1.6 | 0 ± 0 |
| Myopic cost rule (ref.) | 5037 ± 1763 | 19.2% ± 7.2% | 52.3 ± 7.3 | 97.2 ± 20.9 | 306 ± 21 | 1005 ± 53 | 1785 ± 760 | 10.32 ± 7.17 | 21.9 ± 3.5 | 0 ± 0 |
| Fleet-aware greedy (ref.) | 4067 ± 1379 | 22.4% ± 6.3% | 47.6 ± 6.6 | 76.0 ± 13.3 | 319 ± 25 | 1008 ± 57 | 1349 ± 590 | 6.69 ± 5.55 | 13.2 ± 2.2 | 0 ± 0 |

![comparison](../results/comparison.png)

95% confidence intervals for mean cost:

| Demand | No batching | Greedy batching | DQN | Always batch (ref.) | Myopic cost rule (ref.) | Fleet-aware greedy (ref.) |
|---|---|---|---|---|---|---|
| low | 919 [853, 985] | 895 [839, 950] | 843 [788, 899] | 1662 [1551, 1773] | 845 [788, 902] | 880 [830, 930] |
| medium | 2321 [2116, 2526] | 2008 [1837, 2179] | 2064 [1874, 2254] | 3715 [3474, 3956] | 2174 [1952, 2396] | 1965 [1798, 2132] |
| high | 4809 [4512, 5106] | 4132 [3856, 4408] | 4436 [4141, 4731] | 6404 [6108, 6699] | 5037 [4687, 5387] | 4067 [3793, 4340] |

## 17. Statistical comparison
Differences are DQN minus baseline; negative favours DQN.

| Demand | Baseline | Cost difference [95% CI] | p (t) | p (Wilcoxon) | DQN cheaper in |
|---|---|---|---|---|---|
| low | No batching | -75.9 [-93.3, -58.5] | 8.6e-14 | 2.4e-14 | 88% |
| low | Greedy batching | -51.6 [-63.7, -39.6] | 2.1e-13 | 7.9e-14 | 87% |
| low | Fleet-aware greedy (ref.) | -37.0 [-54.3, -19.8] | 4.6e-05 | 1.2e-09 | 80% |
| medium | No batching | -256.3 [-305.2, -207.4] | 1.4e-17 | 1.5e-14 | 89% |
| medium | Greedy batching | 56.1 [11.9, 100.4] | 0.013 | 0.048 | 47% |
| medium | Fleet-aware greedy (ref.) | 99.6 [51.2, 148.0] | 9.1e-05 | 0.00031 | 39% |
| high | No batching | -373.1 [-431.2, -314.9] | 1.4e-22 | 5e-16 | 93% |
| high | Greedy batching | 304.0 [240.7, 367.3] | 1.1e-15 | 4.6e-13 | 15% |
| high | Fleet-aware greedy (ref.) | 369.2 [305.8, 432.7] | 4.9e-20 | 4.4e-15 | 12% |
| all | No batching | -235.1 [-264.3, -205.9] | 1.8e-41 | 3.9e-41 | 90% |
| all | Greedy batching | 102.8 [72.0, 133.7] | 2.3e-10 | 2.4e-05 | 50% |
| all | Fleet-aware greedy (ref.) | 143.9 [110.9, 177.0] | 5.7e-16 | 3.3e-10 | 44% |

- **Low demand**: versus greedy, lower cost (-51.6 [-63.7, -39.6]); versus no batching, lower cost (-75.9 [-93.3, -58.5]).
- **Medium demand**: versus greedy, higher cost (56.1 [11.9, 100.4]); versus no batching, lower cost (-256.3 [-305.2, -207.4]).
- **High demand**: versus greedy, higher cost (304.0 [240.7, 367.3]); versus no batching, lower cost (-373.1 [-431.2, -314.9]).

Late deliveries:

- low: DQN 65.6%, greedy 56.4%, no batching 68.6%. Late minutes versus greedy: lower lateness (-32.5 [-37.6, -27.4]).
- medium: DQN 33.7%, greedy 32.4%, no batching 30.6%. Late minutes versus greedy: no clear difference (9.5 [-9.2, 28.2]).
- high: DQN 19.2%, greedy 20.3%, no batching 17.6%. Late minutes versus greedy: higher lateness (115.0 [88.3, 141.7]).

## 18. Training curve
![training](../results/training_curve.png)

Every independently trained seed on the test scenarios (mean 2463.2, range 2447.8–2490.4):

| Training seed | Test cost (all levels) | low | medium | high |
|---|---|---|---|---|
| 0 | 2456.1 | 840 | 2056 | 4473 |
| 1 | 2459.3 | 840 | 2082 | 4456 |
| 2 | 2462.3 | 844 | 2063 | 4480 |
| 3 | 2490.4 | 844 | 2099 | 4528 |
| 4 | 2447.8 | 843 | 2064 | 4436 |

Mean test cost of the tuned greedy rule on the same scenarios is 2345.0. Every training seed is worse than it, so the result is not one unlucky seed.

The intervals in sections 16 and 17 reflect scenario variation for one selected model, not training variation.

## 19. Failure analysis
Robustness at medium demand without retraining:

| Condition (medium demand) | No batch | Greedy | DQN | DQN − greedy [95% CI] |
|---|---|---|---|---|
| training conditions | 2321 | 2008 | 2064 | 56.1 [11.9, 100.4] |
| normal traffic all shift | 1664 | 1509 | 1455 | -53.9 [-87.2, -20.7] |
| peak traffic all shift | 3289 | 2788 | 2956 | 167.9 [109.1, 226.8] |
| 4 riders | 4275 | 3906 | 4026 | 119.9 [77.2, 162.5] |
| 8 riders | 1413 | 1352 | 1260 | -92.1 [-117.2, -66.9] |
| tighter deadlines (buffer 4-8 min) | 2683 | 2398 | 2600 | 202.2 [147.8, 256.5] |
| looser deadlines (buffer 15-25 min) | 1845 | 1577 | 1651 | 74.5 [39.2, 109.8] |
| noisier travel (sigma 0.4) | 2323 | 2053 | 2096 | 42.7 [-8.1, 93.4] |
| demand spike (80 orders) | 8699 | 7832 | 8193 | 360.5 [293.1, 427.9] |

- Conditions where DQN has clearly higher cost than greedy: training conditions, peak traffic all shift, 4 riders, tighter deadlines (buffer 4-8 min), looser deadlines (buffer 15-25 min), demand spike (80 orders).
- Conditions where it has clearly lower cost: normal traffic all shift, 8 riders.
- Lower J does not imply more on-time orders. J charges late *minutes*, so a policy can make more orders slightly late
  while cutting total cost. Compare the on-time column in section 16.
- **How often each policy batches** (accepted per shift): low: DQN 6.1, greedy 8.5; medium: DQN 6.3, greedy 11.9; high: DQN 5.5, greedy 14.3.
- **Load**: with no batching, on-time rates are 69% (low), 31% (medium), 18% (high). Under these assumptions the fleet is overloaded as demand rises,
  so the extra capacity from batching matters a great deal there.
- Possible reasons DQN batches too little under load (hypotheses, not tested): gamma 0.9 discounts the later
  benefit of freeing riders; the committed-cost training reward is not policy-invariant; the state omits much of the
  fleet; and training was limited to 150,000 steps.
- The only choice is yes or no on one pre-selected candidate, and a batched pickup always precedes the earlier drop-off.
- DQN sees more information than the plain greedy rule, so its low-demand gain may come from information as much as
  from anticipating the future.

## 20. Limitations
- The road network is real, but orders, traffic and deadlines are invented and uncalibrated.
- One area, one fleet size in training, one cost function, no handoffs (deliberate scope reduction from the proposal; PPO with action masking replaced by DQN).
- The candidate heuristic and queue rule are fixed and may limit every policy.
- Ready times are assumed known to the dispatcher.
- No held-out demand level: the proposal planned one, but training mixed all three.
- The mentor gave a general assessment of the results and calculations; individual assumptions and cost weights were not separately validated.

## 21. Conclusion
Against a tuned greedy rule, DQN was clearly cheaper only at low demand and clearly more expensive at medium, high demand. Pooled over all levels, the tuned greedy rule is the better policy. DQN learned to do better than never batching. A simple tuned rule is also easier to explain and needs no
training, so DQN is not justified as a general replacement on this evidence. It applies to this simulator only.

## 22. References

[1] Ulmer, M. W., Thomas, B. W., Campbell, A. M., Woyak, N. (2021). The restaurant meal delivery problem. *Transportation Science* 55(1), 75–100. https://doi.org/10.1287/trsc.2020.1000

[2] Jahanshahi, H. et al. (2022). A deep reinforcement learning approach for the meal delivery problem. https://arxiv.org/abs/2104.12000

[3] Hildebrandt, F. D., Thomas, B. W., Ulmer, M. W. (2023). Opportunities for reinforcement learning in stochastic dynamic vehicle routing. *Computers & Operations Research* 150, 106071.

[4] Zhou, C. et al. (2023). Reinforcement learning-based approach for dynamic vehicle routing problem with stochastic demand. *Computers & Industrial Engineering* 182, 109443.

[5] Zong, Z. et al. (2022). MAPDP: cooperative multi-agent reinforcement learning to solve pickup and delivery problems. *AAAI* 36(9), 9980–9988.

[6] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529–533.

[7] Boeing, G. (2017). OSMnx. *Computers, Environment and Urban Systems* 65, 126–139.

[8] Raffin, A. et al. (2021). Stable-Baselines3. *JMLR* 22(268), 1–8.

[9] Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.

[10] Ng, A. Y., Harada, D., Russell, S. (1999). Policy invariance under reward transformations. *ICML*.

Map data, when used: © OpenStreetMap contributors, Open Database License. https://www.openstreetmap.org/copyright
