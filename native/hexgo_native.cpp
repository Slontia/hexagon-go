/**
 * Hex Go — fast MCTS with root-parallel rollouts (C++20).
 * Game rules / hashing must match: src/board.py, src/rules.py, src/positional.py (influence),
 * src/mcts_config.py (parameters passed from Python each call).
 */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int kPass = -1;
constexpr uint8_t kEmpty = 0, kBlack = 1, kWhite = 2;
constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr int kInf = 1'000'000'000;

struct MctsParams {
    int tree_sample_legals = 140;
    int max_rollout_plies = 28;
    int rollout_try_vertices = 18;
    int rollout_scan_vertices = 42;
    double heuristic_w_score = 0.34;
    double heuristic_w_influence = 0.48;
    double heuristic_w_tactics = 0.18;
    double tactics_stone_scale = 0.11;
    double influence_distance_scale = 0.22;
    double exploration = 1.38;
};

struct CellKey {
    uint8_t kind{}; // 0 = down, 1 = up
    int16_t gx{}, gy{};
    bool operator==(const CellKey& o) const {
        return kind == o.kind && gx == o.gx && gy == o.gy;
    }
    bool operator<(const CellKey& o) const {
        if (kind != o.kind) return kind < o.kind;
        if (gx != o.gx) return gx < o.gx;
        return gy < o.gy;
    }
};

using V2 = std::pair<int16_t, int16_t>;
using EdgeKey = std::pair<V2, V2>;

static EdgeKey norm_edge(V2 a, V2 b) {
    if (b < a) std::swap(a, b);
    return EdgeKey{a, b};
}

struct V2Hash {
    size_t operator()(V2 const& p) const noexcept {
        size_t h1 = std::hash<int16_t>{}(p.first);
        size_t h2 = std::hash<int16_t>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

static bool in_unit_hex(double px, double py, int n) {
    const double s3 = std::sqrt(3.0);
    const double vs[6][2] = {{0, 0},
                             {double(n), 0},
                             {1.5 * n, n * s3 / 2},
                             {double(n), n * s3},
                             {0, n * s3},
                             {-0.5 * n, n * s3 / 2}};
    bool inside = false;
    int j = 5;
    for (int i = 0; i < 6; ++i) {
        double xi = vs[i][0], yi = vs[i][1];
        double xj = vs[j][0], yj = vs[j][1];
        double denom = yj - yi;
        if (std::abs(denom) < 1e-15) {
            j = i;
            continue;
        }
        if ((yi > py) != (yj > py) && px < (xj - xi) * (py - yi) / denom + xi)
            inside = !inside;
        j = i;
    }
    return inside;
}

static std::array<V2, 3> corners_raw(const CellKey& c, int shift) {
    int s = shift;
    if (c.kind == 0) {
        return {V2{int16_t(c.gx + s), c.gy},
                V2{int16_t(c.gx + 2 + s), c.gy},
                V2{int16_t(c.gx + 1 + s), int16_t(c.gy + 1)}};
    }
    return {V2{int16_t(c.gx + 1 + s), c.gy},
            V2{int16_t(c.gx + s), int16_t(c.gy + 1)},
            V2{int16_t(c.gx + 2 + s), int16_t(c.gy + 1)}};
}

static bool centroid_in(int n, const CellKey& c) {
    double gx = c.gx, gy = c.gy;
    if ((static_cast<int>(gx + gy) & 1) == 0) {
        double px = (gx + 1) / 2;
        double py = (3 * gy + 1) * std::sqrt(3) / 6;
        return in_unit_hex(px, py, n);
    }
    double px = (gx + 1) / 2;
    double py = (3 * gy + 2) * std::sqrt(3) / 6;
    return in_unit_hex(px, py, n);
}

struct Topology {
    int n{};
    std::vector<CellKey> cell_keys;
    std::vector<std::vector<int>> adj;
    std::vector<std::vector<int>> vertex_cells;
    std::vector<uint8_t> vertex_on_outline;
    int num_vertices() const { return static_cast<int>(vertex_cells.size()); }
};

static Topology build_topology(int n) {
    Topology t;
    t.n = n;
    for (int gy = -2; gy < 2 * n + 4; ++gy) {
        for (int gx = -n - 4; gx < 4 * n + 6; ++gx) {
            CellKey c{};
            c.gx = static_cast<int16_t>(gx);
            c.gy = static_cast<int16_t>(gy);
            if (((gx + gy) & 1) == 0) {
                c.kind = 0;
                if (centroid_in(n, c)) t.cell_keys.push_back(c);
            } else {
                c.kind = 1;
                if (centroid_in(n, c)) t.cell_keys.push_back(c);
            }
        }
    }
    const int nc = static_cast<int>(t.cell_keys.size());
    std::map<CellKey, int> id;
    for (int i = 0; i < nc; ++i) id[t.cell_keys[i]] = i;

    std::map<EdgeKey, std::vector<int>> edge_cells;
    for (int ci = 0; ci < nc; ++ci) {
        auto cs = corners_raw(t.cell_keys[ci], n);
        for (int i = 0; i < 3; ++i) {
            V2 a = cs[static_cast<size_t>(i)];
            V2 b = cs[static_cast<size_t>((i + 1) % 3)];
            edge_cells[norm_edge(a, b)].push_back(ci);
        }
    }
    t.adj.assign(nc, {});
    for (auto& [e, clist] : edge_cells) {
        if (clist.size() == 2) {
            int a = clist[0], b = clist[1];
            t.adj[a].push_back(b);
            t.adj[b].push_back(a);
        }
    }

    std::unordered_set<V2, V2Hash> boundary_v;
    for (auto& [ek, clist] : edge_cells) {
        if (clist.size() == 1) {
            boundary_v.insert(ek.first);
            boundary_v.insert(ek.second);
        }
    }

    std::map<V2, std::vector<int>> vertex_map;
    for (int ci = 0; ci < nc; ++ci) {
        for (auto corner : corners_raw(t.cell_keys[ci], n))
            vertex_map[corner].push_back(ci);
    }
    for (auto& [k, v] : vertex_map) {
        t.vertex_on_outline.push_back(boundary_v.count(k) ? 1 : 0);
        t.vertex_cells.push_back(std::move(v));
    }
    return t;
}

static const Topology& topo_cache(int n) {
    static std::mutex mu;
    static std::unordered_map<int, std::unique_ptr<Topology>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(n);
    if (it == cache.end()) {
        auto p = std::make_unique<Topology>(build_topology(n));
        it = cache.emplace(n, std::move(p)).first;
    }
    return *it->second;
}

static uint64_t fnv_board(const std::vector<uint8_t>& cells) {
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < cells.size(); ++i) {
        uint8_t col = cells[i];
        if (col == kEmpty) continue;
        uint8_t c_byte = col;
        size_t idx = i;
        for (int k = 0; k < 5; ++k) {
            uint8_t byte =
                (k < 4) ? static_cast<uint8_t>((idx >> (24 - 8 * k)) & 0xFF) : c_byte;
            h ^= byte;
            h = (h * kFnvPrime) & 0xFFFFFFFFFFFFFFFFULL;
        }
    }
    return h;
}

inline uint8_t opp(uint8_t p) { return p == kBlack ? kWhite : kBlack; }

static std::vector<int> empty_cells_of_vertex(const Topology& t, const std::vector<uint8_t>& cells,
                                              int vid) {
    std::vector<int> out;
    for (int ci : t.vertex_cells[static_cast<size_t>(vid)]) {
        if (cells[static_cast<size_t>(ci)] == kEmpty) out.push_back(ci);
    }
    return out;
}

static void collect_group(const Topology& t, const std::vector<uint8_t>& cells, int start,
                          uint8_t color, std::vector<int>& out, std::vector<uint8_t>& vis) {
    out.clear();
    if (cells[static_cast<size_t>(start)] != color) return;
    vis.assign(cells.size(), 0);
    std::vector<int> st = {start};
    while (!st.empty()) {
        int cur = st.back();
        st.pop_back();
        if (vis[static_cast<size_t>(cur)]) continue;
        vis[static_cast<size_t>(cur)] = 1;
        out.push_back(cur);
        for (int nb : t.adj[static_cast<size_t>(cur)]) {
            if (cells[static_cast<size_t>(nb)] == color && !vis[static_cast<size_t>(nb)])
                st.push_back(nb);
        }
    }
}

static int liberties_count(const Topology& t, const std::vector<uint8_t>& cells,
                           const std::vector<int>& group) {
    std::unordered_set<int> lib;
    for (int c : group) {
        for (int nb : t.adj[static_cast<size_t>(c)]) {
            if (cells[static_cast<size_t>(nb)] == kEmpty) lib.insert(nb);
        }
    }
    return static_cast<int>(lib.size());
}

static bool cells_share_play_vertex(const Topology& t, int ca, int cb) {
    for (int v = 0; v < t.num_vertices(); ++v) {
        const auto& vc = t.vertex_cells[static_cast<size_t>(v)];
        bool ha = false, hb = false;
        for (int ci : vc) {
            if (ci == ca) ha = true;
            if (ci == cb) hb = true;
            if (ha && hb) return true;
        }
    }
    return false;
}

static bool is_atari_threat_overlay(const Topology& t, const std::vector<uint8_t>& cells,
                                    const std::vector<int>& group_cells) {
    std::unordered_set<int> lib;
    for (int ci : group_cells) {
        for (int nb : t.adj[static_cast<size_t>(ci)]) {
            if (cells[static_cast<size_t>(nb)] == kEmpty) lib.insert(nb);
        }
    }
    if (lib.size() == 1) return true;
    if (lib.size() == 2) {
        int x = *lib.begin();
        int y = *std::next(lib.begin());
        return cells_share_play_vertex(t, x, y);
    }
    return false;
}

static double atari_tactics_signal(const Topology& t, const std::vector<uint8_t>& cells,
                                   uint8_t for_color, double stone_scale) {
    auto count_atari_stones = [&](uint8_t c) -> int {
        std::vector<uint8_t> seen(cells.size(), 0);
        std::vector<int> group;
        std::vector<uint8_t> vis;
        int total = 0;
        const int nc = static_cast<int>(cells.size());
        for (int i = 0; i < nc; ++i) {
            if (cells[static_cast<size_t>(i)] != c || seen[static_cast<size_t>(i)]) continue;
            collect_group(t, cells, i, c, group, vis);
            for (int g : group) seen[static_cast<size_t>(g)] = 1;
            if (is_atari_threat_overlay(t, cells, group))
                total += static_cast<int>(group.size());
        }
        return total;
    };
    int own = count_atari_stones(for_color);
    int op = count_atari_stones(opp(for_color));
    double v = std::tanh(static_cast<double>(op - own) * stone_scale);
    return std::max(-1.0, std::min(1.0, v));
}

static void fill_vertex_cands_ordered(const Topology& t, const std::vector<uint8_t>& cells,
                                      std::mt19937_64& rng, std::vector<int>& out) {
    std::vector<int> interior, outline;
    for (int v = 0; v < t.num_vertices(); ++v) {
        if (empty_cells_of_vertex(t, cells, v).empty()) continue;
        if (t.vertex_on_outline[static_cast<size_t>(v)])
            outline.push_back(v);
        else
            interior.push_back(v);
    }
    std::shuffle(interior.begin(), interior.end(), rng);
    std::shuffle(outline.begin(), outline.end(), rng);
    out.clear();
    out.reserve(interior.size() + outline.size());
    out.insert(out.end(), interior.begin(), interior.end());
    out.insert(out.end(), outline.begin(), outline.end());
}

static void remove_dead(const Topology& t, std::vector<uint8_t>& cells, uint8_t color) {
    std::vector<int> group;
    std::vector<uint8_t> vis;
    std::vector<uint8_t> seen(cells.size(), 0);
    for (size_t i = 0; i < cells.size(); ++i) {
        if (seen[i] || cells[i] != color) continue;
        collect_group(t, cells, static_cast<int>(i), color, group, vis);
        for (int g : group) seen[static_cast<size_t>(g)] = 1;
        if (liberties_count(t, cells, group) == 0) {
            for (int g : group) cells[static_cast<size_t>(g)] = kEmpty;
        }
    }
}

static bool apply_move_no_ko_inplace(const Topology& t, std::vector<uint8_t>& cells, int vid,
                                     uint8_t color) {
    auto empty = empty_cells_of_vertex(t, cells, vid);
    if (empty.empty()) return false;
    for (int ci : empty) cells[static_cast<size_t>(ci)] = color;
    remove_dead(t, cells, opp(color));
    remove_dead(t, cells, color);
    return true;
}

static bool apply_move_ko_new(const Topology& t, const std::vector<uint8_t>& cells_in, int vid,
                              uint8_t color, const std::unordered_set<uint64_t>& hist,
                              std::vector<uint8_t>& out_cells, uint64_t& out_hash) {
    out_cells = cells_in;
    if (!apply_move_no_ko_inplace(t, out_cells, vid, color)) return false;
    out_hash = fnv_board(out_cells);
    if (hist.count(out_hash)) return false;
    return true;
}

static void score_board(const Topology& t, const std::vector<uint8_t>& cells, int& black,
                        int& white) {
    black = white = 0;
    for (uint8_t c : cells) {
        if (c == kBlack) ++black;
        else if (c == kWhite) ++white;
    }
    const int nc = static_cast<int>(cells.size());
    std::vector<uint8_t> vis(static_cast<size_t>(nc), 0);
    for (int i = 0; i < nc; ++i) {
        if (cells[static_cast<size_t>(i)] != kEmpty || vis[static_cast<size_t>(i)]) continue;
        std::vector<int> q = {i};
        std::unordered_set<int> group;
        std::unordered_set<uint8_t> border;
        while (!q.empty()) {
            int cur = q.back();
            q.pop_back();
            if (group.count(cur)) continue;
            group.insert(cur);
            for (int nb : t.adj[static_cast<size_t>(cur)]) {
                uint8_t bc = cells[static_cast<size_t>(nb)];
                if (bc == kEmpty) {
                    if (!group.count(nb)) q.push_back(nb);
                } else if (bc == kBlack || bc == kWhite) {
                    border.insert(bc);
                }
            }
        }
        for (int g : group) vis[static_cast<size_t>(g)] = 1;
        if (border.size() == 1) {
            uint8_t owner = *border.begin();
            if (owner == kBlack) black += static_cast<int>(group.size());
            else
                white += static_cast<int>(group.size());
        }
    }
}

static void min_dist_network(const Topology& t, const std::vector<uint8_t>& cells, uint8_t src_color,
                             std::vector<int>& dist) {
    const int nc = static_cast<int>(cells.size());
    dist.assign(static_cast<size_t>(nc), kInf);
    std::deque<int> q;
    uint8_t op = opp(src_color);
    for (int i = 0; i < nc; ++i) {
        if (cells[static_cast<size_t>(i)] == src_color) {
            dist[static_cast<size_t>(i)] = 0;
            q.push_back(i);
        }
    }
    while (!q.empty()) {
        int cur = q.front();
        q.pop_front();
        int d = dist[static_cast<size_t>(cur)];
        for (int nb : t.adj[static_cast<size_t>(cur)]) {
            uint8_t st = cells[static_cast<size_t>(nb)];
            if (st == op) continue;
            int nd = d + 1;
            if (st == kEmpty) {
                if (dist[static_cast<size_t>(nb)] > nd) {
                    dist[static_cast<size_t>(nb)] = nd;
                    q.push_back(nb);
                }
            } else if (st == src_color) {
                if (dist[static_cast<size_t>(nb)] > 0) {
                    dist[static_cast<size_t>(nb)] = 0;
                    q.push_back(nb);
                }
            }
        }
    }
}

static double influence_advantage(const Topology& t, const std::vector<uint8_t>& cells,
                                  uint8_t for_color, double scale) {
    std::vector<int> db, dw;
    min_dist_network(t, cells, kBlack, db);
    min_dist_network(t, cells, kWhite, dw);
    double acc = 0;
    int n = 0;
    const int nc = static_cast<int>(cells.size());
    for (int i = 0; i < nc; ++i) {
        if (cells[static_cast<size_t>(i)] != kEmpty) continue;
        int b = db[static_cast<size_t>(i)], w = dw[static_cast<size_t>(i)];
        if (b >= kInf && w >= kInf) continue;
        if (for_color == kBlack)
            acc += std::tanh((w - b) * scale);
        else
            acc += std::tanh((b - w) * scale);
        ++n;
    }
    if (n == 0) return 0;
    double v = acc / n;
    return std::max(-1.0, std::min(1.0, v));
}

static double heuristic_outcome(const Topology& t, const std::vector<uint8_t>& cells, uint8_t starter,
                                const MctsParams& p) {
    int sb = 0, sw = 0;
    score_board(t, cells, sb, sw);
    double denom = static_cast<double>(sb + sw) + 1e-6;
    double score_signal = (starter == kBlack ? (sb - sw) : (sw - sb)) / denom;
    score_signal = std::max(-1.0, std::min(1.0, score_signal));
    double inf_signal = influence_advantage(t, cells, starter, p.influence_distance_scale);
    double tac = atari_tactics_signal(t, cells, starter, p.tactics_stone_scale);
    double v = p.heuristic_w_score * score_signal + p.heuristic_w_influence * inf_signal +
               p.heuristic_w_tactics * tac;
    return std::max(-1.0, std::min(1.0, v));
}

struct GameState {
    const Topology* topo{};
    std::vector<uint8_t> cells;
    uint8_t player = kBlack;
    std::vector<uint64_t> history;
    int consecutive_passes = 0;
    bool over = false;
    int8_t winner = -1; // -1 ongoing, 0 draw, 1 black, 2 white

    GameState copy() const {
        GameState g;
        g.topo = topo;
        g.cells = cells;
        g.player = player;
        g.history = history;
        g.consecutive_passes = consecutive_passes;
        g.over = over;
        g.winner = winner;
        return g;
    }

    std::unordered_set<uint64_t> hist_set() const {
        return std::unordered_set<uint64_t>(history.begin(), history.end());
    }

    void end_game() {
        over = true;
        int sb = 0, sw = 0;
        score_board(*topo, cells, sb, sw);
        if (sb > sw) winner = 1;
        else if (sw > sb) winner = 2;
        else
            winner = 0;
    }

    void pass_turn() {
        if (over) return;
        ++consecutive_passes;
        if (consecutive_passes >= 2)
            end_game();
        else
            player = opp(player);
    }

    bool play_vertex(int vid) {
        if (over) return false;
        std::vector<uint8_t> next;
        uint64_t nh = 0;
        auto hs = hist_set();
        if (!apply_move_ko_new(*topo, cells, vid, player, hs, next, nh)) return false;
        cells = std::move(next);
        history.push_back(nh);
        consecutive_passes = 0;
        player = opp(player);
        return true;
    }

    void step_rollout(int action) {
        if (action == kPass) {
            ++consecutive_passes;
            if (consecutive_passes >= 2) {
                end_game();
            } else
                player = opp(player);
            return;
        }
        apply_move_no_ko_inplace(*topo, cells, action, player);
        consecutive_passes = 0;
        player = opp(player);
    }
};

static double rollout_value(GameState g, std::mt19937_64& rng, const MctsParams& p,
                            const std::atomic<bool>* cancel) {
    uint8_t starter = g.player;
    if (g.over) {
        if (g.winner == 0) return 0;
        if (g.winner == 1) return starter == kBlack ? 1.0 : -1.0;
        return starter == kWhite ? 1.0 : -1.0;
    }
    for (int pl = 0; pl < p.max_rollout_plies; ++pl) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return 0;
        if (g.over) break;
        std::vector<int> cands;
        fill_vertex_cands_ordered(*g.topo, g.cells, rng, cands);
        std::vector<int> legal;
        for (size_t i = 0; i < cands.size() && i < static_cast<size_t>(p.rollout_scan_vertices); ++i) {
            int vid = cands[i];
            std::vector<uint8_t> test = g.cells;
            if (apply_move_no_ko_inplace(*g.topo, test, vid, g.player)) {
                legal.push_back(vid);
                if (static_cast<int>(legal.size()) >= p.rollout_try_vertices) break;
            }
        }
        legal.push_back(kPass);
        int pick = legal[static_cast<size_t>(rng() % static_cast<unsigned long>(legal.size()))];
        g.step_rollout(pick);
    }
    if (g.over) {
        if (g.winner == 0) return 0;
        if (g.winner == 1) return starter == kBlack ? 1.0 : -1.0;
        return starter == kWhite ? 1.0 : -1.0;
    }
    return heuristic_outcome(*g.topo, g.cells, starter, p);
}

struct MCTSNode {
    MCTSNode* parent = nullptr;
    int action = 0;
    std::vector<std::unique_ptr<MCTSNode>> children;
    std::vector<int> untried;
    int64_t visits = 0;
    double value_sum = 0;
};

static double uct_val(MCTSNode* parent, MCTSNode* child, double c_puct) {
    if (child->visits == 0) return std::numeric_limits<double>::infinity();
    double exploit = -child->value_sum / static_cast<double>(child->visits);
    double explore =
        c_puct * std::sqrt(std::log(static_cast<double>(parent->visits + 1)) / child->visits);
    return exploit + explore;
}

static std::vector<int> legal_actions_tree_fn(GameState& g, std::mt19937_64& rng,
                                                const MctsParams& p,
                                                const std::atomic<bool>* cancel,
                                                bool include_pass) {
    if (g.over) return {};
    std::vector<int> cands;
    fill_vertex_cands_ordered(*g.topo, g.cells, rng, cands);
    auto hs = g.hist_set();
    std::vector<int> legal;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cancel && (i % 16 == 0) && cancel->load(std::memory_order_relaxed)) return {};
        if (static_cast<int>(legal.size()) >= p.tree_sample_legals) break;
        int vid = cands[i];
        std::vector<uint8_t> next;
        uint64_t nh = 0;
        if (apply_move_ko_new(*g.topo, g.cells, vid, g.player, hs, next, nh)) legal.push_back(vid);
    }
    if (legal.empty()) return {kPass};
    if (!include_pass) {
        std::shuffle(legal.begin(), legal.end(), rng);
        return legal;
    }
    legal.push_back(kPass);
    std::shuffle(legal.begin(), legal.end(), rng);
    return legal;
}

static void step_game_tree(GameState& g, int action) {
    if (action == kPass)
        g.pass_turn();
    else
        g.play_vertex(action);
}

static int run_mcts_thread(const Topology& topo, GameState root_state, int iterations, uint64_t seed,
                           const MctsParams& p, const std::atomic<bool>* cancel) {
    std::mt19937_64 rng(seed);
    if (root_state.over) return kPass;

    GameState snap = root_state.copy();
    const bool root_include_pass = root_state.consecutive_passes > 0;
    auto acts0 = legal_actions_tree_fn(snap, rng, p, cancel, root_include_pass);
    if (acts0.empty()) return kPass;

    MCTSNode root;
    root.untried = acts0;

    for (int it = 0; it < iterations; ++it) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;
        MCTSNode* node = &root;
        GameState state = root_state.copy();
        std::vector<MCTSNode*> path = {node};

        while (!state.over) {
            if (!node->untried.empty()) {
                size_t pick = static_cast<size_t>(rng() % node->untried.size());
                int a = node->untried[pick];
                node->untried.erase(node->untried.begin() + static_cast<long>(pick));
                auto child = std::make_unique<MCTSNode>();
                child->parent = node;
                child->action = a;
                MCTSNode* ch = child.get();
                node->children.push_back(std::move(child));
                step_game_tree(state, a);
                path.push_back(ch);
                node = ch;
                if (!state.over) {
                    auto ua = legal_actions_tree_fn(state, rng, p, cancel, true);
                    node->untried = ua;
                }
                break;
            }
            if (!node->children.empty()) {
                MCTSNode* best = nullptr;
                double bestv = -1e300;
                for (auto& c : node->children) {
                    double u = uct_val(node, c.get(), p.exploration);
                    if (u > bestv) {
                        bestv = u;
                        best = c.get();
                    }
                }
                if (!best) break;
                step_game_tree(state, best->action);
                path.push_back(best);
                node = best;
            } else
                break;
        }

        double z = rollout_value(std::move(state), rng, p, cancel);
        double v = z;
        for (auto itp = path.rbegin(); itp != path.rend(); ++itp) {
            (*itp)->visits += 1;
            (*itp)->value_sum += v;
            v = -v;
        }
    }

    if (root.children.empty()) return acts0[0];
    MCTSNode* best = root.children[0].get();
    for (auto& c : root.children) {
        if (c->visits > best->visits || (c->visits == best->visits && c->value_sum > best->value_sum))
            best = c.get();
    }
    return best->action;
}

static int choose_move_native_impl(int n, py::buffer colors_buf, int current_py, py::list history_py,
                                   int consecutive_passes, bool over, int winner_code, int iterations,
                                   uint64_t seed, py::object cancel_py, const MctsParams& p,
                                   int num_threads) {
    const Topology& topo = topo_cache(n);
    py::buffer_info buf = colors_buf.request();
    if (buf.ndim != 1) throw std::runtime_error("colors must be 1d");
    size_t nc = topo.cell_keys.size();
    if (static_cast<size_t>(buf.shape[0]) != nc)
        throw std::runtime_error("colors length mismatch for board size");

    auto* ptr = static_cast<const uint8_t*>(buf.ptr);
    std::vector<uint8_t> cells(nc);
    for (size_t i = 0; i < nc; ++i) cells[i] = ptr[i];

    GameState root;
    root.topo = &topo;
    root.cells = std::move(cells);
    root.player = (current_py == 0) ? kBlack : kWhite;
    for (auto h : history_py) {
        root.history.push_back(py::cast<uint64_t>(h));
    }
    root.consecutive_passes = consecutive_passes;
    root.over = over;
    if (over) {
        if (winner_code == 0) root.winner = 0;
        else if (winner_code == 1)
            root.winner = 1;
        else if (winner_code == 2)
            root.winner = 2;
        else
            root.winner = -1;
    }

    if (root.over) return kPass;

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    if (num_threads <= 0) num_threads = hw;
    if (num_threads > hw) num_threads = hw;
    if (num_threads < 1) num_threads = 1;

    if (iterations < 1) iterations = 1;
    int base = iterations / num_threads;
    int rem = iterations % num_threads;

    std::mutex mu;
    std::vector<int> votes;
    std::vector<std::thread> threads;
    {
        py::gil_scoped_release unlock;
        for (int t = 0; t < num_threads; ++t) {
            int it_local = base + (t < rem ? 1 : 0);
            uint64_t th_seed = seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(t + 1));
            threads.emplace_back([&, it_local, th_seed]() {
                int a = run_mcts_thread(topo, root.copy(), it_local, th_seed, p, nullptr);
                std::lock_guard<std::mutex> lk(mu);
                votes.push_back(a);
            });
        }
        for (auto& th : threads) th.join();
    }

    if (votes.empty())
        return run_mcts_thread(topo, root.copy(), iterations, seed, p, nullptr);

    std::unordered_map<int, int> tally;
    for (int v : votes) ++tally[v];
    int best_a = votes[0];
    int best_c = -1;
    for (auto& [a, c] : tally) {
        if (c > best_c) {
            best_c = c;
            best_a = a;
        }
    }
    return best_a;
}

} // namespace

static MctsParams params_from_py(const py::dict& d) {
    MctsParams p;
    if (d.contains("tree_sample_legals")) p.tree_sample_legals = py::cast<int>(d["tree_sample_legals"]);
    if (d.contains("max_rollout_plies")) p.max_rollout_plies = py::cast<int>(d["max_rollout_plies"]);
    if (d.contains("rollout_try_vertices"))
        p.rollout_try_vertices = py::cast<int>(d["rollout_try_vertices"]);
    if (d.contains("rollout_scan_vertices"))
        p.rollout_scan_vertices = py::cast<int>(d["rollout_scan_vertices"]);
    if (d.contains("heuristic_w_score")) p.heuristic_w_score = py::cast<double>(d["heuristic_w_score"]);
    if (d.contains("heuristic_w_influence"))
        p.heuristic_w_influence = py::cast<double>(d["heuristic_w_influence"]);
    if (d.contains("heuristic_w_tactics"))
        p.heuristic_w_tactics = py::cast<double>(d["heuristic_w_tactics"]);
    if (d.contains("tactics_stone_scale"))
        p.tactics_stone_scale = py::cast<double>(d["tactics_stone_scale"]);
    if (d.contains("influence_distance_scale"))
        p.influence_distance_scale = py::cast<double>(d["influence_distance_scale"]);
    if (d.contains("exploration")) p.exploration = py::cast<double>(d["exploration"]);
    return p;
}

static int winner_to_code(const py::object& w, bool over) {
    if (!over) return -1;
    if (w.is_none()) return 0; // draw
    std::string s = py::cast<std::string>(py::str(w));
    if (s == "BLACK") return 1;
    if (s == "WHITE") return 2;
    return 0;
}

PYBIND11_MODULE(hexgo_native, m) {
    m.doc() = "Hex Go native MCTS (C++20)";
    m.def(
        "choose_move",
        [](int n, py::buffer colors, const std::string& current_player,
           py::list history, int consecutive_passes, bool over, py::object winner, int iterations,
           py::object seed_obj, py::object cancel_event, py::dict params, int num_threads) {
            int cur = (current_player == "BLACK") ? 0 : 1;
            uint64_t seed = 0;
            if (!seed_obj.is_none()) seed = py::cast<uint64_t>(seed_obj);
            else {
                std::random_device rd;
                seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
            }
            int wc = winner_to_code(winner, over);
            MctsParams p = params_from_py(params);
            return choose_move_native_impl(n, colors, cur, history, consecutive_passes, over, wc,
                                           iterations, seed, cancel_event, p, num_threads);
        },
        py::arg("n"), py::arg("colors"), py::arg("current_player"), py::arg("history"),
        py::arg("consecutive_passes"), py::arg("over"), py::arg("winner"), py::arg("iterations"),
        py::arg("seed") = py::none(), py::arg("cancel_event") = py::none(),
        py::arg("params") = py::dict{}, py::arg("num_threads") = 0);
}
