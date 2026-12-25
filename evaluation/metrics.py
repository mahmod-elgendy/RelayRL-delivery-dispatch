METRICS = {  # key: (label, higher_is_better)
    "cost": ("Operating cost J", False), "on_time_rate": ("On-time rate", True),
    "avg_delivery_min": ("Mean delivery time (min)", False),
    "p90_delivery_min": ("P90 delivery time (min)", False),
    "fleet_km": ("Fleet distance (km)", False), "fleet_min": ("Fleet minutes", False),
    "late_min": ("Total late minutes", False), "unserved": ("Unserved orders", False),
    "batches": ("Accepted batches", True), "utilisation": ("Fleet utilisation", True),
    "violations": ("Constraint violations", False)}
