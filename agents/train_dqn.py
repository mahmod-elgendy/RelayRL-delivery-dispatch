"""Train DQN on randomised-demand episodes.  python -m agents.train_dqn [--timesteps N --seeds 0 1]"""
import argparse, csv, json, platform, shutil, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from environment.config import ROOT, load_config
from environment.delivery_env import DeliveryEnv
from environment.order_generator import DEMAND_LEVELS
from agents.agent import make_dqn_policy
from agents.rollout import run_episode

def validation_cost(cfg, policy, env, per_level=None):
    v = cfg["seeds"]["validation"]
    seeds = range(v["start"], v["start"] + (per_level or v["count"]))
    return float(np.mean([run_episode(env, policy, s, d)["cost"] for d in DEMAND_LEVELS for s in seeds]))

class ValidationCallback(BaseCallback):
    def __init__(self, cfg, path, seed):
        super().__init__()
        self.cfg, self.path, self.seed = cfg, path, seed
        self.env, self.best, self.rows = DeliveryEnv(cfg), np.inf, []

    def _on_step(self):
        every = self.cfg["dqn"]["eval_every"]
        if self.num_timesteps % every == 0:
            cost = validation_cost(self.cfg, make_dqn_policy(self.model), self.env)
            self.rows.append({"train_seed": self.seed, "timestep": self.num_timesteps, "val_cost": cost})
            if cost < self.best:
                self.best = cost
                self.model.save(self.path)
        return True

def train_one(seed, timesteps, out_dir, overrides=None):
    torch.set_num_threads(1)
    cfg = load_config()
    cfg["dqn"].update(overrides or {})
    p = cfg["dqn"]
    env = Monitor(DeliveryEnv(cfg, reward_scale=cfg["reward"]["train_scale"],
                              train_seed_start=cfg["seeds"]["train_start"],
                              reward_mode=p["reward_mode"]))
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                policy_kwargs={"net_arch": p["net_arch"]},
                **{k: p[k] for k in ("learning_rate", "gamma", "buffer_size", "batch_size",
                                     "learning_starts", "train_freq", "target_update_interval",
                                     "exploration_fraction", "exploration_final_eps")})
    path = f"{out_dir}/dqn_seed{seed}.zip"
    callback = ValidationCallback(cfg, path, seed)
    start = time.time()
    model.learn(timesteps, callback=callback)
    if not callback.rows:                      # very short runs: still save and score a model
        cost = validation_cost(cfg, make_dqn_policy(model), callback.env)
        callback.rows.append({"train_seed": seed, "timestep": timesteps, "val_cost": cost})
        callback.best = cost
        model.save(path)
    scale = cfg["reward"]["train_scale"]
    episodes = [{"train_seed": seed, "episode": i, "timestep": int(np.sum(env.get_episode_lengths()[:i + 1])),
                 "reward": r / scale, "length": n}
                for i, (r, n) in enumerate(zip(env.get_episode_rewards(), env.get_episode_lengths()))]
    print(f"seed {seed}: best validation cost {callback.best:.1f} in {time.time() - start:.0f}s", flush=True)
    return seed, callback.best, episodes, callback.rows

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=cfg["dqn"]["total_timesteps"])
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg["dqn"]["train_seeds"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    models, results = ROOT / "models", ROOT / "results"
    models.mkdir(exist_ok=True), results.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(train_one, args.seeds, [args.timesteps] * len(args.seeds),
                             [str(models)] * len(args.seeds)))
    best_seed, best_cost = min(((s, c) for s, c, _, _ in runs), key=lambda x: x[1])
    shutil.copy(models / f"dqn_seed{best_seed}.zip", models / "dqn_agent.zip")
    write_csv(results / "training_log.csv", [r for run in runs for r in run[2]])
    write_csv(results / "validation_log.csv", [r for run in runs for r in run[3]])
    json.dump({"selected_seed": best_seed, "validation_cost": best_cost, "timesteps": args.timesteps,
               "train_seeds": args.seeds, "python": platform.python_version(),
               "torch": torch.__version__, "config": cfg},
              open(results / "training_config.json", "w"), indent=2)
    print(f"selected seed {best_seed} (validation cost {best_cost:.1f}) -> models/dqn_agent.zip")

if __name__ == "__main__":
    main()
