# Five-minute outline

## 1. RelayRL: when should a rider take a second order? (40 s)
- Scientist Track
- Dynamic order batching for food delivery, 6th of October City
- Question: can RL lower cost and lateness versus dispatch rules?
- Mahmoud Elgendy (202201483)

## 2. Study area and data (40 s)
- Al-Hosary Square, about 2 km radius
- Real OpenStreetMap roads (ODbL): 1607 nodes, 3380 edges
- Orders, deadlines, preparation and traffic are generated
- No Talabat data, no courier GPS

## 3. MDP formulation (55 s)
- Decision: an order arrives and a busy candidate exists; state has 24 features
- Actions: 0 do not batch, 1 accept
- Cost J = fleet min + 0.5 km + 2 late min + 30 unserved
- Training reward includes already-committed cost
- Episode: 2 h of orders, 3 h horizon

## 4. Environment and DQN (45 s)
- Custom discrete-event Gymnasium environment
- Stable-Baselines3 DQN, MLP 128-128, CPU
- gamma 0.9, 150,000 steps, 5 seeds
- Selection on validation seeds; test seeds separate

## 5. Results on held-out scenarios (65 s)
- 100 paired scenarios per level; mean cost J
- low: no batching 919, greedy 895, DQN 843
- medium: no batching 2321, greedy 2008, DQN 2064
- high: no batching 4809, greedy 4132, DQN 4436
- Versus greedy by level: low: lower cost; medium: higher cost; high: higher cost
- Overall versus greedy: higher cost (102.8 [72.0, 133.7])

## 6. Demo, limitations, mentor (55 s)
- Live: control center, replay, results page
- Limits: generated demand and traffic; yes/no action only
- Mentor: Dr. Yousry Abdelazem, invited; confirmation pending
