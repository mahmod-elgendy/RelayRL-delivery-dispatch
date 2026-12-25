import numpy as np
import pytest
from environment.delivery_env import DeliveryEnv
from environment.fleet import PICKUP

@pytest.mark.parametrize("seed", range(12))
def test_random_actions_respect_hard_constraints(cfg, net, seed):
    env = DeliveryEnv(cfg, net, n_riders=3 + seed % 4)
    env.reset(seed=seed, options={"demand": ["low", "medium", "high"][seed % 3]})
    rng, done = np.random.default_rng(seed), False
    while not done:
        _, _, done, _, info = env.step(int(rng.integers(2)))
        for r in env.riders:
            assert len(r.active_orders()) <= cfg["sim"]["capacity"]
            for oid in r.active_orders():                      # pickup stays ahead of drop-off
                kinds = [s.kind for s in r.stops if s.order == oid]
                assert kinds in (["pickup", "dropoff"], ["dropoff"])
    assert info["metrics"]["violations"] == 0
    assigned = [e[2] for e in env.events if e[1] in ("assign", "batch")]
    assert len(assigned) == len(set(assigned)), "an order was assigned twice"
    for o in env.orders:
        if o.delivered_at is not None:
            assert o.arrival <= o.ready <= o.picked_at <= o.delivered_at

def test_batch_plan_collects_new_order_before_existing_delivery(cfg, net):
    env = DeliveryEnv(cfg, net)
    env.reset(seed=5, options={"demand": "medium"})
    for _ in range(10):
        d = env.decision
        kinds = [(s.order, s.kind) for s in d["plan"]]
        new, old = d["order"], d["existing"]
        assert kinds.index((new, PICKUP)) < kinds.index((old, "dropoff")) < kinds.index((new, "dropoff"))
        env.step(0)
        if env.done:
            break

def test_cannot_assign_busy_rider(cfg, net):
    env = DeliveryEnv(cfg, net)
    env.reset(seed=2)
    busy = next(r for r in env.riders if not r.idle)
    free_order = next(o for o in env.orders if o.rider is None)
    with pytest.raises(AssertionError):
        env._assign_idle(free_order, busy)
