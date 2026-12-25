"""Build the offline road network, service locations and travel matrix (run once).

  python -m scripts.prepare_map --source osm                 # download via OSMnx
  python -m scripts.prepare_map --source file --osm-file x.osm
  python -m scripts.prepare_map --source synthetic           # labelled fallback
  --source auto (default) tries osm, then synthetic.
"""
import argparse, datetime, json, math
import numpy as np
from environment.config import ROOT, load_config
from environment.routing import RoadNetwork

DATA = ROOT / "data"
M_PER_DEG = 111_320.0

def xy_to_ll(x, y, lat0, lon0):
    return lat0 + y / M_PER_DEG, lon0 + x / (M_PER_DEG * math.cos(math.radians(lat0)))

def synthetic_network(cfg):
    """Jittered grid with arterials. NOT real streets."""
    import networkx as nx
    a, rng = cfg["study_area"], np.random.default_rng(2024)
    R, step = a["radius_m"], 170
    n = int(R // step)
    pos = {}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * step + rng.normal(0, 18), j * step + rng.normal(0, 18)
            if math.hypot(x, y) <= R:
                pos[(i, j)] = (x, y)
    G = nx.DiGraph()
    for (i, j) in pos:
        for di, dj in ((1, 0), (0, 1)):
            k = (i + di, j + dj)
            if k not in pos:
                continue
            line = j if di else i
            cls = "primary" if line == 0 else "secondary" if line % 4 == 0 else "residential"
            if cls == "residential" and rng.random() < 0.14:
                continue
            length = math.dist(pos[(i, j)], pos[k])
            oneway = cls == "residential" and rng.random() < 0.08
            G.add_edge((i, j), k, length=length, cls=cls)
            if not oneway:
                G.add_edge(k, (i, j), length=length, cls=cls)
    G = G.subgraph(max(nx.strongly_connected_components(G), key=len))
    ids = {v: m for m, v in enumerate(sorted(G.nodes))}
    nodes = [list(xy_to_ll(*pos[v], a["lat"], a["lon"])) for v in sorted(G.nodes)]
    edges = []
    for u, v, d in G.edges(data=True):
        edges.append([ids[u], ids[v], round(d["length"], 1), cfg["speeds_kph"][d["cls"]], d["cls"],
                      [nodes[ids[u]], nodes[ids[v]]]])
    return nodes, edges

def osm_network(cfg, osm_file=None):
    import osmnx as ox
    ox.settings.overpass_url = "https://overpass.private.coffee/api"
    ox.settings.overpass_rate_limit = False
    a = cfg["study_area"]
    if osm_file:
        G = ox.graph_from_xml(osm_file, retain_all=True)
    else:
        G = ox.graph_from_point((a["lat"], a["lon"]), dist=a["radius_m"], network_type="drive")
    G = ox.truncate.largest_component(G, strongly=True)
    ids = {v: m for m, v in enumerate(G.nodes)}
    nodes = [[G.nodes[v]["y"], G.nodes[v]["x"]] for v in G.nodes]
    edges = []
    for u, v, d in G.edges(data=True):
        cls = d.get("highway", "default")
        cls = (cls[0] if isinstance(cls, list) else cls).replace("_link", "")
        speed = cfg["speeds_kph"].get(cls, cfg["speeds_kph"]["default"])
        geom = ([[y, x] for x, y in d["geometry"].coords] if "geometry" in d
                else [nodes[ids[u]], nodes[ids[v]]])
        edges.append([ids[u], ids[v], round(float(d["length"]), 1), speed, cls, geom])
    return nodes, edges

def sample_locations(nodes, edges, cfg):
    a, lc = cfg["study_area"], cfg["locations"]
    rng = np.random.default_rng(lc["seed"])
    ll = np.array(nodes)
    dist = np.hypot((ll[:, 0] - a["lat"]) * M_PER_DEG,
                    (ll[:, 1] - a["lon"]) * M_PER_DEG * math.cos(math.radians(a["lat"])))
    arterial = {u for u, v, _, _, c, _ in edges if c in ("primary", "secondary", "tertiary")}
    inside = np.where(dist <= a["radius_m"])[0]
    # restaurants favour arterials and the centre; customers favour residential streets
    wr = np.array([(3.0 if i in arterial else 1.0) * math.exp(-dist[i] / 1200) for i in inside])
    wc = np.array([0.4 if i in arterial else 1.0 for i in inside])
    rest = rng.choice(inside, lc["restaurants"], replace=False, p=wr / wr.sum())
    free = ~np.isin(inside, rest)
    cust = rng.choice(inside[free], lc["customers"], replace=False, p=wc[free] / wc[free].sum())
    start = rng.choice(inside, lc["rider_starts"], replace=False)
    locs = []
    for kind, arr in (("restaurant", rest), ("customer", cust), ("rider_start", start)):
        for k, node in enumerate(arr):
            locs.append({"id": f"{kind[0].upper()}{k:02d}", "kind": kind, "node": int(node),
                         "lat": nodes[node][0], "lon": nodes[node][1]})
    return locs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "osm", "file", "synthetic"], default="auto")
    ap.add_argument("--osm-file")
    args = ap.parse_args()
    cfg = load_config()
    note = ""
    source = args.source
    if source in ("auto", "osm"):
        try:
            nodes, edges = osm_network(cfg)
            source = "osm"
        except Exception as e:
            if source == "osm":
                raise
            note = f"OSM download failed ({type(e).__name__}); synthetic fallback used."
            print(note)
            source = "synthetic"
    if source == "file":
        nodes, edges = osm_network(cfg, args.osm_file)
        source = "osm"
    if source == "synthetic":
        nodes, edges = synthetic_network(cfg)

    DATA.mkdir(exist_ok=True)
    meta = {"source": source, "created": datetime.date.today().isoformat(), "note": note,
            "study_area": cfg["study_area"], "n_nodes": len(nodes), "n_edges": len(edges)}
    locs = sample_locations(nodes, edges, cfg)
    json.dump({"meta": meta, "nodes": nodes, "edges": edges}, open(DATA / "network.json", "w"))
    json.dump(locs, open(DATA / "locations.json", "w"), indent=1)
    feats = [{"type": "Feature", "properties": {"highway": c, "length_m": l, "speed_kph": s},
              "geometry": {"type": "LineString", "coordinates": [[x, y] for y, x in g]}}
             for _, _, l, s, c, g in edges]
    json.dump({"type": "FeatureCollection", "metadata": meta, "features": feats},
              open(DATA / "roads.geojson", "w"))
    net = RoadNetwork(DATA)
    tm, km = net.location_matrix()
    json.dump({"unit": "free-flow minutes and km", "ids": [l["id"] for l in locs],
               "minutes": np.round(tm, 3).tolist(), "km": np.round(km, 3).tolist()},
              open(DATA / "travel_matrix.json", "w"))
    what = ("**Real OpenStreetMap road data** (c) OpenStreetMap contributors, licensed under the ODbL "
            "(https://www.openstreetmap.org/copyright)." if source == "osm" else
            "**SYNTHETIC street network. These are NOT real roads and NOT OpenStreetMap data.** "
            "It is a jittered grid with assumed arterials, centred on the study-area coordinates. "
            "Replace it with real data: `python -m scripts.run_all --source osm`.")
    (DATA / "DATA_SOURCES.md").write_text(
        f"# Data sources\n\n- Built: {meta['created']}\n- Road network: {what}\n"
        f"- {len(nodes)} nodes, {len(edges)} directed edges. {note}\n"
        "- Restaurant, customer and rider locations: sampled network nodes (not real businesses or people).\n"
        "- Orders, preparation times, deadlines, traffic multipliers and noise: generated (config/config.yaml).\n"
        "- Speeds: assumed per road class. No live or measured Cairo traffic is used.\n")
    print(f"{source}: {len(nodes)} nodes, {len(edges)} edges, {len(locs)} locations")

if __name__ == "__main__":
    main()
