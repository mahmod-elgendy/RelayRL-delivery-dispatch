# Speaker notes

## 1. RelayRL: when should a rider take a second order?
A second order can save riding time, but it can make both customers late. We test whether an agent can learn when it is worth it.

## 2. Study area and data
The roads are from OpenStreetMap. Everything about orders and traffic is our assumption.

## 3. MDP formulation
Routing and candidate choice are fixed heuristics. RL only answers yes or no. The plain incremental reward failed to learn, so training also charges committed cost.

## 4. Environment and DQN
Gamma was lowered from the planned 0.98 based on validation ablations.

## 5. Results on held-out scenarios
State the honest reading: compare with tuned greedy, not only with no batching. Mention on-time rate is a separate measure.

## 6. Demo, limitations, mentor
Demo seed 20000, medium demand. Open a decision, switch the map between batched and not batched, then press Compare strategies.
