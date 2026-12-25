"""Riders, routes and batching plans."""
from dataclasses import dataclass, field

PICKUP, DROPOFF = "pickup", "dropoff"

@dataclass
class Stop:
    kind: str
    order: int

@dataclass
class Leg:
    nodes: list
    times: list      # absolute arrival time at each node
    km: list         # cumulative km at each node
    passed: int = 0

@dataclass
class Rider:
    id: int
    node: int
    stops: list = field(default_factory=list)
    leg: Leg | None = None
    free_at: float = 0.0   # time at which the rider can leave `node`
    km: float = 0.0
    busy_minutes: float = 0.0
    history: list = field(default_factory=list)   # (leg nodes, times) for replay

    def active_orders(self):
        return sorted({s.order for s in self.stops})

    @property
    def idle(self):
        return not self.stops

def batch_plan(rider, new_order_id, locked_first):
    """New pickup goes before the existing delivery; new delivery goes last."""
    stops = list(rider.stops)
    new_p, new_d = Stop(PICKUP, new_order_id), Stop(DROPOFF, new_order_id)
    if stops[0].kind == PICKUP:          # first order not collected yet: P1, P2, D1, D2
        head, tail = stops[:1], stops[1:]
    elif locked_first:                   # pragma: no cover - such riders are never candidates
        raise ValueError("cannot divert a rider who is handing over a delivery")
    else:                                # P2, D1, D2
        head, tail = [], stops
    return head + [new_p] + tail + [new_d]
