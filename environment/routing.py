"""Offline shortest-path layer. Time-optimal paths from every road node to every service location."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

class RoadNetwork:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        net = json.load(open(data_dir / "network.json"))
        self.meta, self.coords, self.edges = net["meta"], net["nodes"], net["edges"]
        self.locations = json.load(open(data_dir / "locations.json"))
        n = len(self.coords)
        best = {}
        for u, v, length, speed, cls, geom in self.edges:
            minutes = length / (speed / 3.6) / 60
            if (u, v) not in best or minutes < best[u, v][0]:
                best[u, v] = (minutes, length / 1000, geom)
        self.best = best
        u, v = np.array(list(best)).T
        w = np.array([b[0] for b in best.values()])
        reverse = csr_matrix((w, (v, u)), shape=(n, n))
        targets = [l["node"] for l in self.locations]
        self.minutes, self.next = dijkstra(reverse, indices=targets, return_predecessors=True)
        self.km = np.zeros_like(self.minutes)
        for k in range(len(targets)):
            for node in np.argsort(self.minutes[k]):
                nxt = self.next[k, node]
                if nxt >= 0:
                    self.km[k, node] = self.km[k, nxt] + best[node, nxt][1]

    def travel(self, node, loc):
        """(free-flow minutes, km) from a road node to service location index `loc`."""
        return float(self.minutes[loc, node]), float(self.km[loc, node])

    def path(self, node, loc):
        out = [int(node)]
        while self.next[loc, out[-1]] >= 0:
            out.append(int(self.next[loc, out[-1]]))
        return out

    def polyline(self, nodes):
        pts = [self.coords[nodes[0]]]
        for a, b in zip(nodes, nodes[1:]):
            pts.extend(self.best[a, b][2][1:])
        return pts

    def location_matrix(self):
        nodes = [l["node"] for l in self.locations]
        return self.minutes[:, nodes].T, self.km[:, nodes].T
