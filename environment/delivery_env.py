"""Discrete-event delivery simulator wrapped as a Gymnasium environment.

A decision point is an order arrival for which a feasible busy-rider batch candidate exists.
Everything else (idle-rider dispatch, queueing, movement) is handled automatically."""
from copy import deepcopy
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import ROOT, load_config
from .routing import RoadNetwork
from .order_generator import generate_scenario, DEMAND_LEVELS
from .fleet import Rider, Stop, Leg, batch_plan, PICKUP, DROPOFF
from .reward import late_minutes, operating_cost

FEATURES = [
    "direct_trip", "new_slack_batch", "new_slack_alternative", "cand_x", "cand_y",
    "existing_picked_up", "existing_slack_now", "existing_slack_batch", "current_route_min",
    "to_restaurant", "restaurant_to_existing_dest", "existing_dest_to_new_customer",
    "added_route_min", "added_km", "batch_late_min", "alternative_route_min",
    "alternative_late_min", "idle_share", "busy_share", "pending", "time", "demand",
    "traffic_excess", "prep_remaining"]

class DeliveryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, net=None, demand=None, traffic="mixed", n_riders=None,
                 reward_scale=1.0, train_seed_start=None, reward_mode="realized"):
        self.cfg = cfg or load_config()
        self.net = net or RoadNetwork(ROOT / "data")
        self.sim = self.cfg["sim"]
        self.fixed_demand, self.traffic = demand, traffic
        self.n_riders = n_riders or self.sim["n_riders"]
        self.reward_scale = reward_scale
        self.train_seed_start = train_seed_start
        assert reward_mode in ("realized", "committed")
        self.reward_mode = reward_mode
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-1.0, 1.0, (len(FEATURES),), np.float32)
        self.loc_node = [l["node"] for l in self.net.locations]
        ll = np.array(self.net.coords)
        self._centre = ll.mean(axis=0)
        self._half = np.maximum((ll.max(axis=0) - ll.min(axis=0)) / 2, 1e-9)

    # ---------------------------------------------------------------- basics
    def traffic_at(self, t):
        mult = self.sim["traffic_multiplier"]
        if self.traffic == "mixed":
            lo, hi = self.sim["mixed_peak_window"]
            return mult["peak"] if lo <= t < hi else mult["normal"]
        return mult[self.traffic]

    def _stop_loc(self, stop):
        o = self.orders[stop.order]
        return o.restaurant if stop.kind == PICKUP else o.customer

    # ---------------------------------------------------------------- reset / step
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if seed is None:
            base = self.train_seed_start or 0
            seed = base + int(self.np_random.integers(0, 1_000_000))
        self.seed_used = seed
        self.demand = (options.get("demand") or self.fixed_demand
                       or DEMAND_LEVELS[int(np.random.default_rng(seed + 99).integers(3))])
        self.orders, starts = generate_scenario(self.net, self.cfg, seed, self.demand, self.n_riders)
        self.riders = [Rider(i, n) for i, n in enumerate(starts)]
        self.now, self.next_order = 0.0, 0
        self.pending, self.events, self.decisions = [], [], []
        self.decision, self.done, self.prev_cost = None, False, 0.0
        self._run_until_decision()
        return self._observe(), {"seed": seed, "demand": self.demand}

    def step(self, action):
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"invalid action {action}")
        if self.decision is not None:
            self._apply(int(action))
            self._run_until_decision()
        else:                          # scenario without any decision point
            self.done = True
        # "committed" (training option) also charges what current routes are already expected to cost;
        # at episode end nothing is left to project, so the rewards still add up to -J.
        cost = self.cost() if self.done or self.reward_mode == "realized" else self.committed_cost()
        reward = -(cost - self.prev_cost) * self.reward_scale
        self.prev_cost = cost
        info = {"cost": self.cost()}
        if self.done:
            info["metrics"] = self.summary()
        return self._observe(), float(reward), self.done, False, info

    # ---------------------------------------------------------------- simulation
    def _completion(self, rider):
        """Start the next leg if needed and return when the current stop finishes."""
        stop = rider.stops[0]
        o, loc = self.orders[stop.order], self._stop_loc(stop)
        if rider.leg is None:
            start = max(rider.free_at, self.now)
            nodes = self.net.path(rider.node, loc)
            noise = o.noise_pickup if stop.kind == PICKUP else o.noise_delivery
            factor = self.traffic_at(start) * noise
            total_min, total_km = self.net.travel(rider.node, loc)
            times = [start + (total_min - float(self.net.minutes[loc, n])) * factor for n in nodes]
            km = [total_km - float(self.net.km[loc, n]) for n in nodes]
            rider.leg = Leg(nodes, times, km)
        arrive = rider.leg.times[-1]
        if stop.kind == PICKUP:
            return max(arrive, o.ready) + self.sim["pickup_service_min"]
        return arrive + self.sim["dropoff_service_min"]

    def _move_km(self, rider, upto):
        leg = rider.leg
        while leg.passed + 1 < len(leg.nodes) and leg.times[leg.passed + 1] <= upto:
            rider.km += leg.km[leg.passed + 1] - leg.km[leg.passed]
            leg.passed += 1

    def _advance(self, t):
        """Move the whole fleet to time t; no stop completes strictly before t except at t."""
        for r in self.riders:
            if r.stops:
                self._completion(r)
                r.busy_minutes += t - self.now
                self._move_km(r, t)
        self.now = t
        for r in self.riders:
            while r.stops and self._completion(r) <= self.now + 1e-9:
                self._finish_stop(r, self._completion(r))

    def _finish_stop(self, r, done_at):
        stop = r.stops.pop(0)
        o = self.orders[stop.order]
        self._move_km(r, float("inf"))
        r.history.append((r.leg.nodes, r.leg.times))
        r.node, r.free_at, r.leg = r.leg.nodes[-1], done_at, None
        if stop.kind == PICKUP:
            o.status, o.picked_at = "picked_up", max(o.ready, done_at - self.sim["pickup_service_min"])
            self.events.append((done_at, "pickup", o.id, r.id))
        else:
            o.status, o.delivered_at = "delivered", done_at
            self.events.append((done_at, "delivery", o.id, r.id))

    def _assign_idle(self, order, rider):
        assert order.rider is None and rider.idle, "invalid assignment"
        order.rider, order.status = rider.id, "assigned"
        rider.stops = [Stop(PICKUP, order.id), Stop(DROPOFF, order.id)]
        rider.free_at = max(rider.free_at, self.now)
        self.events.append((self.now, "assign", order.id, rider.id))

    def _nearest_idle(self, order):
        node = self.loc_node
        idle = [r for r in self.riders if r.idle]
        return min(idle, key=lambda r: (self.net.travel(r.node, order.restaurant)[0], r.id),
                   default=None)

    def _serve_pending(self):
        while self.pending:
            order = self.orders[min(self.pending, key=lambda i: (self.orders[i].deadline, i))]
            rider = self._nearest_idle(order)
            if rider is None:
                return
            self.pending.remove(order.id)
            self._assign_idle(order, rider)

    def _dispatch_ordinary(self, order):
        rider = self._nearest_idle(order)
        if rider is None:
            order.status = "pending"
            self.pending.append(order.id)
            self.events.append((self.now, "queued", order.id, None))
        else:
            self._assign_idle(order, rider)

    def _run_until_decision(self):
        horizon = self.sim["horizon_min"]
        self.decision = None
        while True:
            next_arrival = (self.orders[self.next_order].arrival
                            if self.next_order < len(self.orders) else np.inf)
            next_stop = min((self._completion(r) for r in self.riders if r.stops), default=np.inf)
            t = min(next_arrival, next_stop)
            if t == np.inf or t > horizon:
                if self.pending or any(r.stops for r in self.riders):
                    self._advance(horizon)
                self.done = True
                return
            self._advance(t)
            self._serve_pending()
            if next_arrival <= t:
                order = self.orders[self.next_order]
                self.next_order += 1
                order.status = "arrived"
                self.events.append((self.now, "arrival", order.id, None))
                self.decision = self.find_candidate(order)
                if self.decision is not None:
                    return
                self._dispatch_ordinary(order)

    # ---------------------------------------------------------------- projections
    def project(self, rider, stops):
        """Expected (noise-free) timeline of `stops` for a rider. Does not change state."""
        node, t, km = rider.node, max(rider.free_at, self.now), 0.0
        done, first = {}, True
        for s in stops:
            loc, o = self._stop_loc(s), self.orders[s.order]
            if first and rider.leg is not None and rider.stops and s == rider.stops[0]:
                # keep the leg in progress: expected remaining time of that leg
                leg = rider.leg
                minutes, dist = self.net.travel(rider.node, loc)
                elapsed = self.now - leg.times[0]
                arrive = (leg.times[-1] if self._locked(rider) else
                          self.now + max(0.0, minutes * self.traffic_at(leg.times[0]) - elapsed))
                km += max(0.0, dist - leg.km[leg.passed])
            else:
                if first and rider.leg is not None:       # diversion at the next road node
                    node, t = self._divert_point(rider)
                    k = rider.leg.nodes.index(node)
                    km += rider.leg.km[k] - rider.leg.km[rider.leg.passed]
                minutes, dist = self.net.travel(node, loc)
                arrive = t + minutes * self.traffic_at(t)
                km += dist
            first = False
            if s.kind == PICKUP:
                t = max(arrive, o.ready) + self.sim["pickup_service_min"]
            else:
                t = arrive + self.sim["dropoff_service_min"]
                done[s.order] = t
            node = self.loc_node[loc]
        return {"end": t, "km": km, "delivered": done}

    def _divert_point(self, rider):
        leg = rider.leg
        for node, t in zip(leg.nodes, leg.times):
            if t >= self.now:
                return node, t
        return leg.nodes[-1], self.now

    def _locked(self, rider):
        return rider.leg is not None and rider.leg.times[-1] <= self.now

    def find_candidate(self, order):
        """Deterministic heuristic: the busy rider with one order whose batch route adds least time."""
        best = None
        for r in self.riders:
            if len(r.active_orders()) != 1 or len(r.active_orders()) >= self.sim["capacity"]:
                continue
            if r.stops[0].kind == DROPOFF and self._locked(r):
                continue
            plan = batch_plan(r, order.id, self._locked(r))
            cur, bat = self.project(r, r.stops), self.project(r, plan)
            key = (bat["end"] - cur["end"], r.id)
            if best is None or key < best[0]:
                best = (key, r, plan, cur, bat)
        if best is None:
            return None
        _, rider, plan, cur, bat = best
        old_id = rider.active_orders()[0]
        old = self.orders[old_id]

        idle = self._nearest_idle(order)
        if idle is not None:
            alt = self.project(idle, [Stop(PICKUP, order.id), Stop(DROPOFF, order.id)])
            alt_start, alt_km = self.now, alt["km"]
            alt_min, alt_done = alt["end"] - self.now, alt["delivered"][order.id]
        else:                                   # estimate: first rider to finish, plus the queue
            ends = [(self.project(r, r.stops)["end"], r) for r in self.riders]
            alt_start, r = min(ends, key=lambda e: (e[0], e[1].id))
            last = self.loc_node[self._stop_loc(r.stops[-1])]
            to_r, km1 = self.net.travel(last, order.restaurant)
            trip, km2 = self.net.travel(self.loc_node[order.restaurant], order.customer)
            m = self.traffic_at(alt_start)
            picked = max(alt_start + to_r * m, order.ready) + self.sim["pickup_service_min"]
            alt_done = picked + trip * m + self.sim["dropoff_service_min"]
            alt_min, alt_km = alt_done - alt_start, km1 + km2
            alt_done += 3.0 * len(self.pending)
        return {
            "order": order.id, "rider": rider.id, "existing": old_id, "plan": plan,
            "idle_rider": None if idle is None else idle.id,
            "current_end": cur["end"], "batch_end": bat["end"],
            "added_min": bat["end"] - cur["end"], "added_km": bat["km"] - cur["km"],
            "existing_eta_now": cur["delivered"][old_id],
            "existing_eta_batch": bat["delivered"][old_id],
            "new_eta_batch": bat["delivered"][order.id],
            "new_eta_alt": alt_done, "alt_min": alt_min, "alt_km": alt_km,
            "existing_slack_now": old.deadline - cur["delivered"][old_id],
            "existing_slack_batch": old.deadline - bat["delivered"][old_id],
            "new_slack_batch": order.deadline - bat["delivered"][order.id],
            "new_slack_alt": order.deadline - alt_done,
        }

    def _apply(self, action):
        d = self.decision
        order, rider = self.orders[d["order"]], self.riders[d["rider"]]
        if action == 1:
            assert order.rider is None and len(rider.active_orders()) < self.sim["capacity"]
            if d["plan"][0] != rider.stops[0] and rider.leg is not None:   # divert
                node, t = self._divert_point(rider)
                k = rider.leg.nodes.index(node)
                rider.km += rider.leg.km[k] - rider.leg.km[rider.leg.passed]
                rider.history.append((rider.leg.nodes[:k + 1], rider.leg.times[:k + 1]))
                rider.node, rider.free_at, rider.leg = node, t, None
            rider.stops = list(d["plan"])
            order.rider, order.status, order.batched = rider.id, "assigned", True
            self.events.append((self.now, "batch", order.id, rider.id))
        else:
            self.events.append((self.now, "reject_batch", order.id, rider.id))
            self._dispatch_ordinary(order)
        self.decisions.append({**{k: v for k, v in d.items() if k != "plan"},
                               "time": self.now, "action": action})

    # ---------------------------------------------------------------- observation
    def _observe(self):
        d = self.decision
        if d is None:
            return np.zeros(len(FEATURES), np.float32)
        o, r, old = self.orders[d["order"]], self.riders[d["rider"]], self.orders[d["existing"]]
        rn, on = self.loc_node[o.restaurant], self.loc_node[old.customer]
        m = self.traffic_at(self.now)
        xy = (np.array(self.net.coords[r.node]) - self._centre) / self._half
        late = lambda *s: sum(max(0.0, -v) for v in s)
        values = [
            self.net.travel(rn, o.customer)[0] * m / 15,
            d["new_slack_batch"] / 30, d["new_slack_alt"] / 30, xy[1], xy[0],
            float(old.picked_at is not None), d["existing_slack_now"] / 30,
            d["existing_slack_batch"] / 30, (d["current_end"] - self.now) / 30,
            self.net.travel(r.node, o.restaurant)[0] * m / 15,
            self.net.travel(rn, old.customer)[0] * m / 15,
            self.net.travel(on, o.customer)[0] * m / 15,
            d["added_min"] / 20, d["added_km"] / 5,
            late(d["existing_slack_batch"], d["new_slack_batch"]) / 20,
            d["alt_min"] / 30,
            late(d["new_slack_alt"], d["existing_slack_now"]) / 20,
            sum(x.idle for x in self.riders) / self.n_riders,
            sum(not x.idle for x in self.riders) / self.n_riders,
            len(self.pending) / 10, self.now / self.sim["horizon_min"],
            DEMAND_LEVELS.index(self.demand) / 2, m - 1, max(0.0, o.ready - self.now) / 20]
        return np.clip(np.array(values, np.float32), -1.0, 1.0)

    # ---------------------------------------------------------------- accounting
    def unserved(self):
        if not self.done:
            return 0
        return sum(o.delivered_at is None for o in self.orders)

    def cost(self):
        return operating_cost(
            self.cfg["reward"], sum(r.busy_minutes for r in self.riders),
            sum(r.km for r in self.riders), late_minutes(self.orders, self.now), self.unserved())

    def committed_cost(self):
        """Realised cost plus the expected (noise-free) cost of work already accepted or queued."""
        minutes = sum(r.busy_minutes for r in self.riders)
        km = sum(r.km for r in self.riders)
        eta, ends = {}, []
        for r in self.riders:
            if r.stops:
                p = self.project(r, r.stops)
                minutes += p["end"] - self.now
                km += p["km"]
                eta.update(p["delivered"])
                ends.append(p["end"])
        for i in self.pending:                 # queued orders are not free
            o = self.orders[i]
            trip, dist = self.net.travel(self.loc_node[o.restaurant], o.customer)
            start = min(ends, default=self.now)
            eta[i] = max(start + 4.0, o.ready) + trip * self.traffic_at(start)
            minutes += eta[i] - start
            km += dist
        late = sum(max(0.0, (o.delivered_at if o.delivered_at is not None
                             else max(self.now, eta.get(o.id, self.now))) - o.deadline)
                   for o in self.orders if o.status != "not_arrived")
        return operating_cost(self.cfg["reward"], minutes, km, late, 0)

    def violations(self):
        cap = precedence = 0
        for r in self.riders:
            cap += len(r.active_orders()) > self.sim["capacity"]
        load = {r.id: 0 for r in self.riders}
        for _, kind, _, rider in sorted(self.events, key=lambda e: (e[0], e[1] != "delivery")):
            if kind in ("assign", "batch"):
                load[rider] += 1
                cap += load[rider] > self.sim["capacity"]
            elif kind == "delivery":
                load[rider] -= 1
        for o in self.orders:
            if o.delivered_at is not None:
                precedence += (o.picked_at is None or o.picked_at < o.ready - 1e-9
                               or o.delivered_at < o.picked_at)
        return int(cap + precedence)

    def summary(self):
        done = [o for o in self.orders if o.delivered_at is not None]
        times = [o.delivered_at - o.arrival for o in done]
        n = max(len(self.orders), 1)
        minutes = sum(r.busy_minutes for r in self.riders)
        return {
            "orders": len(self.orders), "delivered": len(done),
            "on_time_rate": sum(o.delivered_at <= o.deadline + 1e-9 for o in done) / n,
            "avg_delivery_min": float(np.mean(times)) if times else 0.0,
            "p90_delivery_min": float(np.percentile(times, 90)) if times else 0.0,
            "fleet_km": sum(r.km for r in self.riders), "fleet_min": minutes,
            "late_min": late_minutes(self.orders, self.now), "unserved": self.unserved(),
            "batches": sum(o.batched for o in self.orders), "decisions": len(self.decisions),
            "utilisation": minutes / (self.n_riders * max(self.now, 1e-9)),
            "cost": self.cost(), "violations": self.violations()}

    def clone(self):
        """Independent copy of the simulator state (network and config are shared)."""
        memo = {id(self.net): self.net, id(self.cfg): self.cfg}
        return deepcopy(self, memo)
