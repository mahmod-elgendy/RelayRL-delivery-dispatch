"""One-seed hyper-parameter ablation, scored on VALIDATION scenarios only.  python -m scripts.tune_dqn"""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from environment.config import ROOT
from environment.routing import RoadNetwork
from agents.train_dqn import train_one, write_csv

LARGE = {"learning_rate": 5e-4, "buffer_size": 100000, "batch_size": 128, "target_update_interval": 2000}
SHAPED = {"reward_mode": "committed"}
ROUNDS = {
    "realized": (300_000, {
        "realized_g0.98": {"gamma": 0.98},
        "realized_g0.90": {"gamma": 0.90},
        "realized_g0.98_large": {**LARGE, "gamma": 0.98},
        "realized_g0.90_large": {**LARGE, "gamma": 0.90}}),
    "committed": (150_000, {
        "committed_g0.98": {**SHAPED, "gamma": 0.98},
        "committed_g0.90": {**SHAPED, "gamma": 0.90},
        "committed_g0.98_large": {**SHAPED, **LARGE, "gamma": 0.98},
        "committed_g0.90_large": {**SHAPED, **LARGE, "gamma": 0.90}}),
}

def main():
    import argparse, csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=list(ROUNDS), default="committed")
    name_of_round = ap.parse_args().round
    steps, variants = ROUNDS[name_of_round]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(2) as pool:
        dirs = [tempfile.mkdtemp(dir=tmp) for _ in variants]
        base = {"reward_mode": "realized"}
        runs = pool.map(train_one, [0] * len(variants), [steps] * len(variants), dirs,
                        [{**base, **v} for v in variants.values()])
        rows = [{"variant": n, "timesteps": steps, "best_val_cost": round(r[1], 1),
                 "final_val_cost": round(r[3][-1]["val_cost"], 1),
                 "road_data": RoadNetwork(ROOT / "data").meta["source"]} for n, r in zip(variants, runs)]
    path = ROOT / "results" / "dqn_tuning.csv"
    old = list(csv.DictReader(open(path))) if path.exists() else []
    write_csv(path, [r for r in old if r["variant"] not in variants] + rows)
    for r in rows:
        print(r)

if __name__ == "__main__":
    main()
