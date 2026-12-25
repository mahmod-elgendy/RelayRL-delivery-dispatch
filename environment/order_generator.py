"""Seeded Poisson order stream. All randomness of an episode is drawn here, up front,
so that every policy facing the same seed sees exactly the same scenario."""
from dataclasses import dataclass
import numpy as np

DEMAND_LEVELS = ["low", "medium", "high"]

@dataclass
class Order:
    id: int
    restaurant: int          # location index
    customer: int
    arrival: float
    ready: float
    deadline: float
    noise_pickup: float      # travel-time factor of the leg to the restaurant
    noise_delivery: float    # travel-time factor of the leg to the customer
    status: str = "not_arrived"
    rider: int | None = None
    picked_at: float | None = None
    delivered_at: float | None = None
    batched: bool = False

def generate_scenario(net, cfg, seed, demand, n_riders):
    sim = cfg["sim"]
    order_rng, fleet_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    kinds = [l["kind"] for l in net.locations]
    rest = [i for i, k in enumerate(kinds) if k == "restaurant"]
    cust = [i for i, k in enumerate(kinds) if k == "customer"]
    starts = [i for i, k in enumerate(kinds) if k == "rider_start"]
    rate = sim["demand_orders"][demand] / sim["arrival_window_min"]
    sigma = sim["travel_noise_sigma"]
    orders, t = [], 0.0
    while True:
        t += order_rng.exponential(1 / rate)
        if t > sim["arrival_window_min"]:
            break
        r, c = int(order_rng.choice(rest)), int(order_rng.choice(cust))
        ready = t + order_rng.uniform(*sim["prep_min"])
        direct = net.travel(net.locations[r]["node"], c)[0]
        deadline = ready + direct + order_rng.uniform(*sim["buffer_min"])
        noise = order_rng.lognormal(-sigma ** 2 / 2, sigma, 2)
        orders.append(Order(len(orders), r, c, float(t), float(ready), float(deadline),
                            float(noise[0]), float(noise[1])))
    start_nodes = [net.locations[int(i)]["node"] for i in fleet_rng.choice(starts, n_riders)]
    return orders, start_nodes
