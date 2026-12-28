# RelayRL

**Adaptive dynamic order batching for last-mile food delivery in 6th of October City, Egypt.**
DSAI 402 reinforcement-learning project, Scientist Track. Team 27 (RelayRL): Mahmoud Elgendy (202201483).

> A research simulation. Orders, deadlines and traffic are generated. It is **not** connected to Talabat or live courier GPS.

![Rider replay on the 6th of October road network](docs/map_tiles.png)

## Research question
Can a reinforcement-learning agent learn *when* a busy rider should accept a second order before finishing the current
delivery, lowering operating cost and late deliveries compared with dispatch rules?

## Architecture
![RelayRL architecture](docs/architecture.png)

## How it works
1. An order arrives. A fixed heuristic picks the best busy rider as the **candidate**.
2. A DQN agent chooses **0 = do not batch** (nearest idle rider, or queue) or **1 = batch**.
3. The simulator recalculates routes and delivery times, and moves on to the next event.

| Part | Choice |
|---|---|
| State | 24 normalised numbers: detour, deadline slack, idle riders, queue, traffic and more |
| Action | Discrete(2) |
| Cost | J = fleet-min + 0.5·fleet-km + 2·late-min + 30·unserved |
| Algorithm | Stable-Baselines3 DQN, MLP 128-128, gamma 0.9, 150,000 steps, 5 seeds |
| Training reward | Change in realised **plus already-committed** cost |
| Baselines | No batching, greedy (tuned on validation seeds), plus reference rules |

Scope: rider-to-rider handoffs and PPO from the original proposal are **not** implemented.

## Quick start (Python 3.11)
**Windows (PowerShell)**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address localhost
```
**Mac or Linux**
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address localhost
```
Open http://localhost:8501. The app loads the saved model and never trains.

## Demo
- **Windows:** double-click `start_demo.bat`, then open **Episode Replay** and press **▶ Play**.
- **Backup with no setup:** open `docs/demo_animation.html` in any browser. It plays an example shift offline.

## Dashboard
- **Dispatch Control Center:** inspect each batching decision, compare strategies, edit inputs in a sandbox.
- **Episode Replay:** animated riders on the map, event log and timeline.
- **Research & Results:** comparison, training curves, statistics, robustness and failure analysis.

![Episode replay with metrics and event log](docs/episode_replay.png)

## Results
<!-- results:start -->
Road data: **real OpenStreetMap roads**. Mean operating cost J (lower is better) over 100 unseen scenarios per demand level.

| Demand | No batching | Greedy (tuned) | DQN |
|---|---|---|---|
| low | 919 | 895 | 843 |
| medium | 2321 | 2008 | 2064 |
| high | 4809 | 4132 | 4436 |

DQN minus baseline, pooled, with 95% CI: against no batching: lower cost (-235.1 [-264.3, -205.9]); against greedy batching: higher cost (102.8 [72.0, 133.7]); against fleet-aware greedy (ref.): higher cost (143.9 [110.9, 177.0]).

Constraint violations: 0.
<!-- results:end -->

![Policy comparison](results/comparison.png)
![Training curves](results/training_curve.png)

Full analysis, including where the agent fails: [reports/final_report.md](reports/final_report.md).

## Reproduce
Install `requirements-dev.txt` first. On Windows also run `$env:PYTHONUTF8=1`, and use `.\.venv\Scripts\python`.
```bash
python -m scripts.run_all --source osm      # map, tuning, training, evaluation, report, tests
```
| Step | Command |
|---|---|
| Download roads | `python -m scripts.prepare_map --source osm` |
| Train | `python -m agents.train_dqn` |
| Evaluate | `python -m evaluation.evaluate` |
| Report, slides, README results | `python -m scripts.make_report` |
| Tests | `python -m pytest -q tests` |

After changing the map you must retrain and re-evaluate, or the model and results belong to the old map.

## Docker
CPU only. The default command serves the dashboard and prints the test-set evaluation to the log.
```bash
docker build --platform linux/amd64 -t mahmodgendy/dsai402-2627-relayrl:final .
docker run --rm -p 8501:8501 mahmodgendy/dsai402-2627-relayrl:final
```
Read-only run with a writable output folder (create `out` first; on Linux `chmod 777 out`):
```bash
docker run --rm -p 8501:8501 --read-only --tmpfs /tmp:size=2g --cpus 4 --memory 8g \
  -v "$PWD/out:/out" mahmodgendy/dsai402-2627-relayrl:final
```

## Project layout
| Folder | Contents |
|---|---|
| `environment/` | Gymnasium simulator, routing, orders, riders, reward |
| `agents/` | DQN training and loading, baselines |
| `evaluation/` | Paired evaluation and statistics |
| `app.py`, `viz.py` | Dashboard and maps |
| `data/`, `models/`, `results/` | Road network, trained weights, logs and plots |
| `reports/`, `presentation/`, `docs/` | Report, slides, screenshots |
| `tests/` | Environment, constraint, reward and reproducibility tests |

## Limitations
Demand, traffic and deadlines are uncalibrated assumptions; the action is only yes or no; the state omits much of the
fleet. See the report for the full list.

## Attribution
Map data © OpenStreetMap contributors, [Open Database License](https://www.openstreetmap.org/copyright).
