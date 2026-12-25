from dataclasses import astuple
from helpers import play
from environment.delivery_env import DeliveryEnv
from environment.order_generator import generate_scenario
from agents.baselines import never_batch, always_batch

def test_same_seed_same_scenario(cfg, net):
    a, b = (generate_scenario(net, cfg, 42, "medium", 6) for _ in range(2))
    assert [astuple(o) for o in a[0]] == [astuple(o) for o in b[0]] and a[1] == b[1]
    assert [astuple(o) for o in generate_scenario(net, cfg, 43, "medium", 6)[0]] != [astuple(o) for o in a[0]]

def test_same_seed_same_episode(cfg, net):
    env = DeliveryEnv(cfg, net)
    assert play(env, 9, "high", always_batch)[1] == play(env, 9, "high", always_batch)[1]

def test_policies_see_identical_scenarios(cfg, net):
    """Orders and travel noise must not depend on the policy's actions."""
    fixed = lambda o: (o.id, o.restaurant, o.customer, o.arrival, o.ready, o.deadline,
                       o.noise_pickup, o.noise_delivery)
    seen = []
    for policy in (never_batch, always_batch):
        env = DeliveryEnv(cfg, net)
        play(env, 11, "medium", policy)
        seen.append([fixed(o) for o in env.orders])
    assert seen[0] == seen[1]

def test_clone_is_independent(cfg, net):
    env = DeliveryEnv(cfg, net)
    env.reset(seed=4)
    copy = env.clone()
    env.step(1)
    assert len(copy.events) < len(env.events)
