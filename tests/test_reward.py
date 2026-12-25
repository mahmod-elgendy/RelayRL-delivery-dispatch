import pytest
from helpers import play
from environment.delivery_env import DeliveryEnv
from environment.reward import operating_cost
from agents.baselines import never_batch, always_batch

@pytest.mark.parametrize("mode", ["realized", "committed"])
@pytest.mark.parametrize("policy", [never_batch, always_batch])
def test_rewards_sum_to_minus_cost(cfg, net, mode, policy):
    env = DeliveryEnv(cfg, net, reward_scale=0.1, reward_mode=mode)
    total, info = play(env, 7, "high", policy)
    m, w = info["metrics"], cfg["reward"]
    expected = operating_cost(w, m["fleet_min"], m["fleet_km"], m["late_min"], m["unserved"])
    assert m["cost"] == pytest.approx(expected)
    assert total == pytest.approx(-0.1 * expected)

def test_unserved_orders_are_penalised(cfg, net):
    env = DeliveryEnv(cfg, net, n_riders=1)
    _, info = play(env, 1, "high", never_batch)
    m = info["metrics"]
    assert m["unserved"] > 0 and m["cost"] >= cfg["reward"]["w_unserved"] * m["unserved"]

def test_late_minutes_match_orders(cfg, net):
    env = DeliveryEnv(cfg, net)
    _, info = play(env, 3, "high", always_batch)
    late = sum(max(0, (o.delivered_at if o.delivered_at is not None else env.now) - o.deadline)
               for o in env.orders if o.status != "not_arrived")
    assert info["metrics"]["late_min"] == pytest.approx(late)
