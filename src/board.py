"""
Hex board of side n: n unit triangle edges per outer edge, 6*n^2 triangular cells (up/down).

Vertex grid (gx, gy) integers at 2x horizontal scale; after shift gx in [0,4n], gy in [0,2n].
Pixels: px = origin_x + gx*unit_w/2, py = origin_y + gy*unit_h.
Metric: Px = gx/2, Py = gy*sqrt(3)/2.

Outline corners (after shift): (n,0), (3n,0), (4n,n), (3n,2n), (n,2n), (0,n).
"""

from __future__ import annotations
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Literal

CellKey = tuple[Literal["d", "u"], int, int]

BLACK = "BLACK"
WHITE = "WHITE"


def opponent(color: str) -> str:
    return WHITE if color == BLACK else BLACK


def _in_unit_hex(px: float, py: float, n: int) -> bool:
    """True if (Px,Py) lies inside flat-top hex of side n (origin bottom-left)."""
    vs = [
        (0.0, 0.0),
        (float(n), 0.0),
        (1.5 * n, n * math.sqrt(3) / 2),
        (float(n), n * math.sqrt(3)),
        (0.0, n * math.sqrt(3)),
        (-0.5 * n, n * math.sqrt(3) / 2),
    ]
    inside = False
    j = len(vs) - 1
    for i in range(len(vs)):
        xi, yi = vs[i]
        xj, yj = vs[j]
        denom = yj - yi
        if abs(denom) < 1e-15:
            j = i
            continue
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / denom + xi:
            inside = not inside
        j = i
    return inside


def _centroid_down(gx: int, gy: int) -> tuple[float, float]:
    return ((gx + 1) / 2, (3 * gy + 1) * math.sqrt(3) / 6)


def _centroid_up(gx: int, gy: int) -> tuple[float, float]:
    return ((gx + 1) / 2, (3 * gy + 2) * math.sqrt(3) / 6)


@dataclass
class Board:
    """
    Flat-top hex board, side n. Cell keys: ('d',gx,gy) point-down, ('u',gx,gy) point-up.
    """
    size: int = 5
    cells: dict[CellKey, Optional[str]] = field(default_factory=dict)

    def __post_init__(self):
        self._gx_shift = self.size
        self._build_cells()
        self._build_adjacency()
        self._build_vertices()

    def _corners_raw(self, cell: CellKey) -> list[tuple[int, int]]:
        kind, gx, gy = cell
        s = self._gx_shift
        if kind == "d":
            return [(gx + s, gy), (gx + 2 + s, gy), (gx + 1 + s, gy + 1)]
        return [(gx + 1 + s, gy), (gx + s, gy + 1), (gx + 2 + s, gy + 1)]

    def _build_cells(self):
        n = self.size
        self.cells = {}
        for gy in range(-2, 2 * n + 4):
            for gx in range(-n - 4, 4 * n + 6):
                if (gx + gy) % 2 == 0:
                    if _in_unit_hex(*_centroid_down(gx, gy), n):
                        self.cells[("d", gx, gy)] = None
                else:
                    if _in_unit_hex(*_centroid_up(gx, gy), n):
                        self.cells[("u", gx, gy)] = None

    def _build_adjacency(self):
        edge_cells: dict[tuple[tuple[int, int], tuple[int, int]], list[CellKey]] = defaultdict(list)
        for cell in self.cells:
            cs = self._corners_raw(cell)
            for i in range(3):
                a, b = cs[i], cs[(i + 1) % 3]
                e = (a, b) if a < b else (b, a)
                edge_cells[e].append(cell)
        self._adj: dict[CellKey, list[CellKey]] = {c: [] for c in self.cells}
        for clist in edge_cells.values():
            if len(clist) == 2:
                a, b = clist[0], clist[1]
                self._adj[a].append(b)
                self._adj[b].append(a)

    def _cell_corners_key(self, cell: CellKey) -> list[tuple[int, int]]:
        return self._corners_raw(cell)

    def _build_vertices(self):
        vertex_map: dict[tuple[int, int], list[CellKey]] = defaultdict(list)
        for cell in self.cells:
            for corner in self._corners_raw(cell):
                vertex_map[corner].append(cell)
        self._vertex_keys = list(vertex_map.keys())
        self._vertex_id = {k: i for i, k in enumerate(self._vertex_keys)}
        self._vertex_cells = {self._vertex_id[k]: v for k, v in vertex_map.items()}
        self._cell_vertices: dict[CellKey, list[int]] = {}
        for cell in self.cells:
            self._cell_vertices[cell] = [self._vertex_id[c] for c in self._corners_raw(cell)]
        self._star_vertex_ids, self._tianyuan_vertex_id = self._compute_star_vertices()
        self._boundary_edges = self._compute_boundary_edges()
        self._boundary_vertex_keys = self._compute_boundary_vertex_keys()

    def _compute_boundary_vertex_keys(self) -> set[tuple[int, int]]:
        """Grid keys of vertices that lie on the outer hex outline."""
        s: set[tuple[int, int]] = set()
        for a, b in self._boundary_edges:
            s.add(a)
            s.add(b)
        return s

    def vertex_on_board_outline(self, vid: int) -> bool:
        """True if this play vertex sits on the board perimeter (outline)."""
        return self.vertex_pixel_key(vid) in self._boundary_vertex_keys

    def _edge_multiplicity(self) -> dict[tuple[tuple[int, int], tuple[int, int]], int]:
        ec: dict[tuple[tuple[int, int], tuple[int, int]], int] = defaultdict(int)
        for cell in self.cells:
            cs = self._corners_raw(cell)
            for i in range(3):
                a, b = cs[i], cs[(i + 1) % 3]
                e = (a, b) if a < b else (b, a)
                ec[e] += 1
        return ec

    def _compute_boundary_edges(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        ec = self._edge_multiplicity()
        edges = []
        for cell in self.cells:
            cs = self._corners_raw(cell)
            for i in range(3):
                a, b = cs[i], cs[(i + 1) % 3]
                e = (a, b) if a < b else (b, a)
                if ec[e] == 1:
                    edges.append((cs[i], cs[(i + 1) % 3]))
        return edges

    def _vertex_neighbor_keys(self) -> dict[tuple[int, int], set[tuple[int, int]]]:
        adj: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        for cell in self.cells:
            cs = self._corners_raw(cell)
            for i in range(3):
                a, b = cs[i], cs[(i + 1) % 3]
                adj[a].add(b)
                adj[b].add(a)
        return adj

    def _walk_straight_ray(
        self,
        center: tuple[int, int],
        first: tuple[int, int],
        vadj: dict[tuple[int, int], set[tuple[int, int]]],
        max_len: int = 48,
    ) -> list[tuple[int, int]]:
        """Walk straight from center through first along the tri grid to the end."""
        path = [center, first]
        prev, curr = center, first
        for _ in range(max_len):
            dx, dy = curr[0] - prev[0], curr[1] - prev[1]
            nxt = None
            for cand in vadj[curr]:
                if cand == prev:
                    continue
                ex, ey = cand[0] - curr[0], cand[1] - curr[1]
                if dx * ey - dy * ex != 0:
                    continue
                if dx * ex + dy * ey <= 0:
                    continue
                nxt = cand
                break
            if nxt is None:
                break
            path.append(nxt)
            prev, curr = curr, nxt
        return path

    def _vertex_on_main_axis(self, v: tuple[int, int], center: tuple[int, int], vadj) -> bool:
        """True if v lies on a corner ray from tengen toward a hex corner."""
        for ni in vadj[center]:
            if v in self._walk_straight_ray(center, ni, vadj):
                return True
        return False

    def _compute_star_vertices(self) -> tuple[set[int], Optional[int]]:
        """
        Star points: tengen, inner ring (distance 5 on corner rays), outer ring
        (distance 10 on corner rays + off-axis distance-10 points for bisector stars).
        Hoshi count depends on size (e.g. 19 at size 14).
        """
        n = self.size
        center_k = (2 * n, n)
        tid = self._vertex_id.get(center_k)
        if tid is None:
            return set(), None

        vadj = self._vertex_neighbor_keys()
        if center_k not in vadj:
            return {tid}, tid

        star_keys: set[tuple[int, int]] = {center_k}
        neigh = sorted(
            vadj[center_k], key=lambda p: math.atan2(p[1] - center_k[1], p[0] - center_k[0])
        )
        for ni in neigh:
            path = self._walk_straight_ray(center_k, ni, vadj)
            if len(path) > 5:
                star_keys.add(path[5])
            if len(path) > 10:
                star_keys.add(path[10])

        dist: dict[tuple[int, int], int] = {center_k: 0}
        q: deque[tuple[int, int]] = deque([center_k])
        while q:
            u = q.popleft()
            for w in vadj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)

        d10_off = [
            v
            for v, d in dist.items()
            if d == 10 and not self._vertex_on_main_axis(v, center_k, vadj)
        ]
        if len(d10_off) >= 6:
            cx, cy = center_k

            def ang_deg(v: tuple[int, int]) -> float:
                return math.degrees(
                    math.atan2((v[1] - cy) * math.sqrt(3) / 2, (v[0] - cx) / 2)
                )

            def ang_diff(a: float, b: float) -> float:
                d = (a - b + 180) % 360 - 180
                return abs(d)

            bis_targets = (30.0, 90.0, 150.0, 210.0, 270.0, 330.0)
            used: set[tuple[int, int]] = set()
            for th in bis_targets:
                pool = [v for v in d10_off if v not in used]
                if not pool:
                    pool = list(d10_off)
                best = min(pool, key=lambda v: ang_diff(ang_deg(v), th))
                star_keys.add(best)
                used.add(best)

        star_ids = {self._vertex_id[k] for k in star_keys if k in self._vertex_id}
        return star_ids, tid

    def boundary_polygon_keys(self) -> list[tuple[int, int]]:
        """Six outline corners in order: top-left, top-right, right, bottom-right, bottom-left, left."""
        n = self.size
        return [
            (n, 0),
            (3 * n, 0),
            (4 * n, n),
            (3 * n, 2 * n),
            (n, 2 * n),
            (0, n),
        ]

    def star_vertex_ids(self) -> set[int]:
        return self._star_vertex_ids

    def tianyuan_vertex_id(self) -> Optional[int]:
        return self._tianyuan_vertex_id

    def boundary_edges(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        return self._boundary_edges

    def all_cells(self) -> list[CellKey]:
        return list(self.cells.keys())

    def get(self, cell: CellKey) -> Optional[str]:
        return self.cells.get(cell)

    def set(self, cell: CellKey, color: Optional[str]):
        self.cells[cell] = color

    def neighbors(self, cell: CellKey) -> list[CellKey]:
        return self._adj.get(cell, [])

    def cells_share_play_vertex(self, c1: CellKey, c2: CellKey) -> bool:
        """
        True if some play vertex touches both triangular cells.

        Edge-sharing triangles always share two corners, so this includes the old
        “共边” case; it also includes **仅共顶点** 的两空三角（一次落子可同时填掉两气）。
        """
        ids1 = self._cell_vertices.get(c1)
        ids2 = self._cell_vertices.get(c2)
        if not ids1 or not ids2:
            return False
        return bool(set(ids1) & set(ids2))

    def vertices(self) -> list[int]:
        return list(range(len(self._vertex_keys)))

    def cells_of_vertex(self, vid: int) -> list[CellKey]:
        return self._vertex_cells.get(vid, [])

    def vertex_pixel_key(self, vid: int) -> tuple[int, int]:
        return self._vertex_keys[vid]

    def empty_cells_of_vertex(self, vid: int) -> list[CellKey]:
        return [c for c in self.cells_of_vertex(vid) if self.cells[c] is None]

    def connected_group(self, cell: CellKey) -> set[CellKey]:
        color = self.cells.get(cell)
        if color is None:
            return set()
        visited: set[CellKey] = set()
        queue = [cell]
        while queue:
            cur = queue.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nb in self.neighbors(cur):
                if nb not in visited and self.cells.get(nb) == color:
                    queue.append(nb)
        return visited

    def liberties(self, group: set[CellKey]) -> int:
        lib: set[CellKey] = set()
        for cell in group:
            for nb in self.neighbors(cell):
                if self.cells.get(nb) is None:
                    lib.add(nb)
        return len(lib)

    def state_hash(self) -> int:
        """
        Portable FNV-1a 64-bit over occupied cells in ``all_cells()`` index order.

        Must match ``native/hexgo_native.cpp`` for Ko + C++ MCTS. (Python's built-in
        ``hash()`` is salted and unsuitable for cross-language replay.)
        """
        fnv_offset = 1469598103934665603
        fnv_prime = 1099511628211
        h = fnv_offset
        for i, cell in enumerate(self.all_cells()):
            col = self.cells.get(cell)
            if col is None:
                continue
            c_byte = 1 if col == BLACK else 2
            for byte in (
                (i >> 24) & 0xFF,
                (i >> 16) & 0xFF,
                (i >> 8) & 0xFF,
                i & 0xFF,
                c_byte,
            ):
                h ^= byte
                h = (h * fnv_prime) & 0xFFFFFFFFFFFFFFFF
        return h

    def copy(self) -> "Board":
        new_board = Board.__new__(Board)
        new_board.size = self.size
        new_board._gx_shift = self._gx_shift
        new_board.cells = dict(self.cells)
        new_board._adj = self._adj
        new_board._vertex_keys = self._vertex_keys
        new_board._vertex_id = self._vertex_id
        new_board._vertex_cells = self._vertex_cells
        new_board._cell_vertices = self._cell_vertices
        new_board._star_vertex_ids = self._star_vertex_ids
        new_board._tianyuan_vertex_id = self._tianyuan_vertex_id
        new_board._boundary_edges = self._boundary_edges
        new_board._boundary_vertex_keys = self._boundary_vertex_keys
        return new_board
