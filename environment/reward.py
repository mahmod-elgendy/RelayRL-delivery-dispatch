"""Operating cost J = w1*fleet_min + w2*fleet_km + w3*late_min + w4*unserved."""

def late_minutes(orders, now):
    total = 0.0
    for o in orders:
        if o.status == "not_arrived":
            continue
        end = o.delivered_at if o.delivered_at is not None else now
        total += max(0.0, end - o.deadline)
    return total

def operating_cost(weights, fleet_min, fleet_km, late_min, unserved):
    return (weights["w_fleet_min"] * fleet_min + weights["w_fleet_km"] * fleet_km
            + weights["w_late_min"] * late_min + weights["w_unserved"] * unserved)
