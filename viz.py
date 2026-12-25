"""Plotly figures for the dashboard. Roads come from local data, so maps work offline."""
import plotly.graph_objects as go
from environment.delivery_env import FEATURES
from environment.fleet import Stop, PICKUP, DROPOFF
from environment.order_generator import DEMAND_LEVELS
from evaluation.metrics import METRICS

RIDER = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#e377c2",
         "#8c564b", "#bcbd22", "#3b3b98"]

def _trace(tiles, pts, **kw):
    lat, lon = [p[0] if p else None for p in pts], [p[1] if p else None for p in pts]
    if tiles:
        return go.Scattermap(lat=lat, lon=lon, **kw)
    if "marker" in kw:
        kw["marker"] = dict(kw["marker"])
    return go.Scatter(x=lon, y=lat, **kw)

def _base(net, tiles):
    major, minor = [], []
    for _, _, _, _, cls, geom in net.edges:
        (major if cls in ("primary", "secondary", "trunk") else minor).extend(geom + [None])
    fig = go.Figure()
    for pts, color, width, name in ((minor, "#c9ced6", 1, "streets"), (major, "#9aa3b0", 2.5, "main roads")):
        fig.add_trace(_trace(tiles, pts, mode="lines", line=dict(color=color, width=width),
                             name=name, hoverinfo="skip"))
    lat, lon = sum(c[0] for c in net.coords) / len(net.coords), sum(c[1] for c in net.coords) / len(net.coords)
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=-0.02))
    if tiles:
        fig.update_layout(map=dict(style="open-street-map", center=dict(lat=lat, lon=lon), zoom=13.4))
    else:
        fig.update_layout(plot_bgcolor="#f7f8fa", xaxis=dict(visible=False),
                          yaxis=dict(visible=False, scaleanchor="x", scaleratio=1.15))
    return fig

def _points(fig, tiles, env, items, name, color, size, symbol="circle"):
    if not items:
        return
    pts = [env.net.coords[node] for node, _ in items]
    marker = dict(color=color, size=size)
    if not tiles:
        marker.update(symbol=symbol, line=dict(width=1, color="white"))
    fig.add_trace(_trace(tiles, pts, mode="markers", marker=marker, name=name,
                         text=[t for _, t in items], hoverinfo="text"))

def _route(env, rider, stops):
    """Road path the rider would follow through `stops` from the next road node."""
    if not stops:
        return []
    node, path = rider.node, []
    if rider.leg is not None:
        node = env._divert_point(rider)[0]
        if stops[0] == rider.stops[0]:
            node = rider.leg.nodes[-1]
            k = rider.leg.nodes.index(env._divert_point(rider)[0])
            path = list(rider.leg.nodes[k:])
    for n, s in enumerate(stops):
        loc = env._stop_loc(s)
        if not (n == 0 and path):
            seg = env.net.path(node, loc)
            path += seg if not path else seg[1:]
        node = env.loc_node[loc]
    return env.net.polyline(path) if path else []

def _position(rider, t):
    """Last road node the rider reached at or before time t."""
    node = None
    for nodes, times in rider.history + ([(rider.leg.nodes, rider.leg.times)] if rider.leg else []):
        for n, when in zip(nodes, times):
            if when <= t:
                node = n
            else:
                return node if node is not None else nodes[0]
    return node if node is not None else rider.node

def state_map(env, view="Current routes", tiles=False):
    fig = _base(env.net, tiles)
    d = env.decision
    for r in env.riders:
        stops = list(r.stops)
        focus = d and r.id == d["rider"]
        if view == "If batched" and focus:
            stops = d["plan"]
        if view == "If not batched" and d and r.id == d["idle_rider"]:
            stops = [Stop(PICKUP, d["order"]), Stop(DROPOFF, d["order"])]
        line = _route(env, r, stops)
        if line:
            fig.add_trace(_trace(tiles, line, mode="lines", name=f"R{r.id + 1} route",
                                 line=dict(color=RIDER[r.id % 10], width=6 if focus else 3)))
    open_ = [o for o in env.orders if o.status != "not_arrived" and o.delivered_at is None]
    tag = lambda o: f"Order #{o.id}<br>{o.status}<br>deadline t={o.deadline:.0f}"
    _points(fig, tiles, env, [(env.loc_node[o.restaurant], tag(o)) for o in open_ if o.picked_at is None],
            "restaurant (open)", "#111827", 11, "square")
    _points(fig, tiles, env, [(env.loc_node[o.customer], tag(o)) for o in open_], "customer", "#6b7280", 9, "diamond")
    if d:
        o = env.orders[d["order"]]
        _points(fig, tiles, env, [(env.loc_node[o.restaurant], "NEW order restaurant")], "new pickup", "#e11d48", 16, "star")
        _points(fig, tiles, env, [(env.loc_node[o.customer], "NEW order customer")], "new drop-off", "#e11d48", 13, "x")
    for r in env.riders:
        _points(fig, tiles, env, [(_position(r, env.now), f"R{r.id + 1}: {len(r.active_orders())}/2 orders")],
                f"R{r.id + 1}", RIDER[r.id % 10], 17)
    return fig

def replay_map(env, t, tiles=False):
    fig = _base(env.net, tiles)
    for r in env.riders:
        trail = []
        legs = r.history + ([(r.leg.nodes, r.leg.times)] if r.leg else [])
        for nodes, times in legs:
            seg = [n for n, when in zip(nodes, times) if t - 12 <= when <= t]
            if len(seg) > 1:
                trail += env.net.polyline(seg) + [None]
        if trail:
            fig.add_trace(_trace(tiles, trail, mode="lines", line=dict(color=RIDER[r.id % 10], width=4),
                                 name=f"R{r.id + 1} last 12 min"))
        _points(fig, tiles, env, [(_position(r, t), f"R{r.id + 1}")], f"R{r.id + 1}", RIDER[r.id % 10], 17)
    open_ = [o for o in env.orders if o.arrival <= t and (o.delivered_at is None or o.delivered_at > t)]
    _points(fig, tiles, env, [(env.loc_node[o.restaurant], f"#{o.id} pickup") for o in open_
                              if o.picked_at is None or o.picked_at > t], "waiting pickup", "#111827", 10, "square")
    _points(fig, tiles, env, [(env.loc_node[o.customer], f"#{o.id} deadline t={o.deadline:.0f}")
                              for o in open_ if o.deadline >= t], "customer", "#6b7280", 9, "diamond")
    _points(fig, tiles, env, [(env.loc_node[o.customer], f"#{o.id} OVERDUE") for o in open_ if o.deadline < t],
            "overdue", "#dc2626", 12, "diamond")
    return fig

def timeline(env, t):
    fig = go.Figure()
    picked = {o.id: o for o in env.orders if o.delivered_at is not None}
    for o in picked.values():
        start = next(e[0] for e in env.events if e[1] in ("assign", "batch") and e[2] == o.id)
        late = o.delivered_at > o.deadline
        fig.add_trace(go.Scatter(
            x=[start, o.delivered_at], y=[f"R{o.rider + 1}"] * 2, mode="lines+markers",
            line=dict(color="#dc2626" if late else "#1f6fb2", width=5 if o.batched else 3),
            marker=dict(size=7, symbol="line-ns-open"), showlegend=False, opacity=0.65,
            text=f"#{o.id} {'batched ' if o.batched else ''}{'late' if late else 'on time'}", hoverinfo="text"))
    fig.add_vline(x=t, line_dash="dash")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=25, b=0), xaxis_title="minutes",
                      title="Assignment to delivery (red = late, thick = batched)",
                      yaxis=dict(categoryorder="array", categoryarray=[f"R{i + 1}" for i in range(env.n_riders)][::-1]))
    return fig

def comparison_bars(summary, metric):
    names = {"no_batch": "No batching", "greedy": "Greedy", "dqn": "DQN"}
    colors = {"no_batch": "#8a8f98", "greedy": "#e08a1e", "dqn": "#1f6fb2"}
    fig = go.Figure()
    for p, label in names.items():
        v = [summary["table"][d][p][metric] for d in DEMAND_LEVELS]
        fig.add_bar(x=DEMAND_LEVELS, y=[a["mean"] for a in v], name=label, marker_color=colors[p],
                    error_y=dict(type="data", array=[a["ci_high"] - a["mean"] for a in v]))
    fig.update_layout(barmode="group", title=f"{METRICS[metric][0]} (mean, 95% CI)", height=420)
    return fig

def difference_hist(diff):
    fig = go.Figure()
    for d in DEMAND_LEVELS:
        fig.add_histogram(x=diff[diff.demand == d].iloc[:, 2], name=d, opacity=0.65)
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(barmode="overlay", height=380, title="Per-scenario cost difference (positive = DQN worse)")
    return fig

# ------------------------------------------------------------------ animation
def _tracks(env):
    """Per rider: list of (times, points) for every driven road segment, following road geometry."""
    tracks = []
    for r in env.riders:
        segs = []
        legs = r.history + ([(r.leg.nodes, r.leg.times)] if r.leg else [])
        for nodes, times in legs:
            for a, b, ta, tb in zip(nodes, nodes[1:], times, times[1:]):
                pts = env.net.best[a, b][2]
                length = [0.0]
                for p, q in zip(pts, pts[1:]):
                    length.append(length[-1] + ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5)
                total = length[-1] or 1.0
                segs.append(([ta + (tb - ta) * x / total for x in length], pts))
        start = env.net.coords[legs[0][0][0]] if legs else env.net.coords[r.node]
        tracks.append((start, segs))
    return tracks

def _where(track, t):
    """Interpolated [lat, lon] of a rider at time t."""
    start, segs = track
    last = start
    for times, pts in segs:
        if t < times[0]:
            break
        if t >= times[-1]:
            last = pts[-1]
            continue
        for k in range(len(times) - 1):
            if times[k] <= t < times[k + 1]:
                f = (t - times[k]) / (times[k + 1] - times[k])
                return [pts[k][0] + f * (pts[k + 1][0] - pts[k][0]),
                        pts[k][1] + f * (pts[k + 1][1] - pts[k][1])]
    return last

def _trail(track, t, span=5.0):
    _, segs = track
    out, previous_end = [], None
    for times, pts in segs:
        if times[-1] < t - span or times[0] > t:
            continue
        if previous_end is not None and times[0] - previous_end > 1e-6:
            out.append(None)
        out += [p for p, when in zip(pts, times) if t - span <= when <= t]
        previous_end = times[-1]
    if out:
        out.append(_where(track, t))
    return out

def animated_map(env, start=0.0, minutes=60.0, step=0.5, frame_ms=120, tiles=False):
    """Riders moving on the map, with Play/Pause and a time scrubber (runs in the browser)."""
    fig = _base(env.net, tiles)
    n_base = len(fig.data)
    tracks = _tracks(env)
    orders = env.orders
    node = env.loc_node
    assigned = {o: (when, kind, rider) for when, kind, o, rider in env.events if kind in ("assign", "batch")}
    delivered = [(o.delivered_at, o) for o in orders if o.delivered_at is not None]
    XY = go.Scattermap if tiles else go.Scatter

    def coords(pts):
        lat, lon = [p[0] if p else None for p in pts], [p[1] if p else None for p in pts]
        return dict(lat=lat, lon=lon) if tiles else dict(x=lon, y=lat)

    def marker(color, size, symbol="circle"):
        return dict(color=color, size=size) if tiles else dict(color=color, size=size, symbol=symbol)

    def dynamic(t):
        traces = [XY(**coords(_trail(tr, t) or [None]), mode="lines", hoverinfo="skip", showlegend=False,
                     line=dict(color=RIDER[i % 10], width=4)) for i, tr in enumerate(tracks)]
        open_ = [o for o in orders if o.arrival <= t and (o.delivered_at is None or o.delivered_at > t)]
        waiting = [o for o in open_ if o.picked_at is None or o.picked_at > t]
        groups = [
            ("waiting pickup", [(node[o.restaurant], f"#{o.id} waiting") for o in waiting],
             marker("#111827", 10, "square")),
            ("customer", [(node[o.customer], f"#{o.id} due t={o.deadline:.0f}") for o in open_ if o.deadline >= t],
             marker("#6b7280", 10, "diamond")),
            ("overdue", [(node[o.customer], f"#{o.id} OVERDUE") for o in open_ if o.deadline < t],
             marker("#dc2626", 13, "diamond")),
            ("just batched (pickup)", [(node[orders[o].restaurant], f"#{o} batched")
                                       for o, (when, kind, _) in assigned.items()
                                       if kind == "batch" and when <= t < when + 4],
             marker("#e11d48", 20, "star")),
        ]
        for name, items, look in groups:
            traces.append(XY(**coords([env.net.coords[n] for n, _ in items] or [None]), mode="markers",
                             name=name, marker=look, text=[x for _, x in items], hoverinfo="text"))
        load = [sum(1 for o, (when, _, rider) in assigned.items()
                    if rider == r.id and when <= t
                    and (orders[o].delivered_at is None or orders[o].delivered_at > t))
                for r in env.riders]
        traces.append(XY(**coords([_where(tr, t) for tr in tracks]), mode="markers+text", name="riders",
                         marker=dict(color=[RIDER[r.id % 10] for r in env.riders],
                                     size=[16 + 6 * n for n in load]),
                         text=[f"R{r.id + 1} ({n})" for r, n in zip(env.riders, load)],
                         textposition="top center", textfont=dict(size=12, color="#111827"), hoverinfo="text"))
        return traces

    def banner(t):
        done = [o for when, o in delivered if when <= t]
        late = sum(o.delivered_at > o.deadline for o in done)
        batches = sum(1 for when, kind, _ in assigned.values() if kind == "batch" and when <= t)
        recent = [f"#{o} {'BATCHED to' if kind == 'batch' else 'assigned to'} R{rider + 1}"
                  for o, (when, kind, rider) in assigned.items() if t - 2 < when <= t]
        return [dict(xref="paper", yref="paper", x=0.01, y=0.99, xanchor="left", yanchor="top",
                     showarrow=False, align="left", bgcolor="rgba(255,255,255,0.9)", bordercolor="#1f6fb2",
                     text=(f"<b>t = {t:.1f} min</b> · delivered {len(done)} ({late} late) · batches {batches}"
                           f"<br>{' · '.join(recent[-3:]) or ' '}"))]

    times = [start + i * step for i in range(int(minutes / step) + 1)]
    first = dynamic(times[0])
    fig.add_traces(first)
    moving = list(range(n_base, n_base + len(first)))
    fig.frames = [go.Frame(name=f"{t:.1f}", data=dynamic(t), traces=moving,
                           layout=dict(annotations=banner(t))) for t in times]
    play = dict(frame=dict(duration=frame_ms, redraw=True), transition=dict(duration=0),
                fromcurrent=True, mode="immediate")
    halt = dict(frame=dict(duration=0, redraw=True), mode="immediate")
    fig.update_layout(
        height=720, annotations=banner(times[0]), margin=dict(l=0, r=0, t=0, b=90),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.02, xanchor="left", yanchor="top",
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="⏸ Pause", method="animate", args=[[None], halt])])],
        sliders=[dict(x=0.18, len=0.82, y=-0.01, currentvalue=dict(prefix="minute ", font=dict(color="#111827")),
                      ticklen=0, minorticklen=0, font=dict(color="rgba(0,0,0,0)"),
                      steps=[dict(label=f"{t:.0f}", method="animate", args=[[f"{t:.1f}"], halt])
                             for t in times])],
        legend=dict(orientation="v", x=0.995, y=0.99, xanchor="right", yanchor="top",
                    bgcolor="rgba(255,255,255,0.85)"))
    if not tiles:   # freeze the axes so the map does not rescale while playing
        lats, lons = [c[0] for c in env.net.coords], [c[1] for c in env.net.coords]
        fig.update_xaxes(range=[min(lons) - .001, max(lons) + .001])
        fig.update_yaxes(range=[min(lats) - .001, max(lats) + .001])
    return fig
