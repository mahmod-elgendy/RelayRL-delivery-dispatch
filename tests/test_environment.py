import json
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from helpers import play
from environment.config import ROOT
from environment.delivery_env import DeliveryEnv, FEATURES
from agents.baselines import always_batch, never_batch

def test_gymnasium_checker(cfg, net):
    check_env(DeliveryEnv(cfg, net), skip_render_check=True)

def test_reset_and_step_formats(cfg, net):
    env = DeliveryEnv(cfg, net)
    obs, info = env.reset(seed=1)
    assert obs.shape == (len(FEATURES),) and env.observation_space.contains(obs) and info["seed"] == 1
    obs, reward, terminated, truncated, info = env.step(1)
    assert env.observation_space.contains(obs) and isinstance(reward, float)
    assert isinstance(terminated, bool) and truncated is False and "cost" in info

@pytest.mark.parametrize("demand", ["low", "medium", "high"])
@pytest.mark.parametrize("policy", [never_batch, always_batch])
def test_episodes_terminate(cfg, net, demand, policy):
    _, info = play(DeliveryEnv(cfg, net), 3, demand, policy)
    m = info["metrics"]
    assert m["delivered"] + m["unserved"] == m["orders"]

def test_invalid_action_and_finished_episode_rejected(cfg, net):
    env = DeliveryEnv(cfg, net)
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(2)
    play(env, 1, "low", never_batch)
    with pytest.raises(RuntimeError):
        env.step(0)

def test_travel_matrix_matches_router(net):
    saved = json.load(open(ROOT / "data" / "travel_matrix.json"))
    minutes, km = net.location_matrix()
    assert np.allclose(saved["minutes"], minutes, atol=1e-3) and np.allclose(saved["km"], km, atol=1e-3)
