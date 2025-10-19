#include <unordered_map>

#define HOTFISH_SAUCE
#include <hotfish/hotfish.hpp>
#include <hotfish/geometry.hpp>

namespace hotfish::geom {

struct EdgeKey {
    int a, b;
    bool operator==(const EdgeKey& o) const noexcept {
        return a == o.a && b == o.b;
    }
};

struct EdgeHash {
    size_t operator()(const EdgeKey& k) const noexcept {
        // A simple integer mix of the two endpoints.
        // Many variants are fine; this one is quick and has low collision
        // rates.
        return (static_cast<size_t>(k.a) * 1315423911u) ^
               static_cast<size_t>(k.b);
    }
};

HOTFISH_PUBLIC SurfaceMesh::SurfaceMesh(const SurfaceMeshData& src) : SurfaceMeshData(src) {
    rebuildConnectivity();
}

void HOTFISH_PUBLIC SurfaceMesh::rebuildConnectivity() {
    const int INVALID = SurfaceMeshData::INVALID;
    const int V = static_cast<int>(vertices.size());
    const int C = static_cast<int>(c2v.size());
    const int L = static_cast<int>(l2c_ofs.size()) - 1;

    // --- 1. c_next / c_prev within each loop ---
    c_next.resize(C);
    c_prev.resize(C);
    for (int l = 0; l < L; ++l) {
        int b = l2c_ofs[l];
        int e = l2c_ofs[l + 1];
        for (int c = b; c < e; ++c) {
            c_next[c] = (c + 1 < e) ? (c + 1) : b;
            c_prev[c] = (c > b) ? (c - 1) : (e - 1);
        }
    }

    // --- 2. Build vertex -> incident corners CSR ---
    v2c_ofs.assign(V + 1, 0);
    for (int c = 0; c < C; ++c) {
        int v = c2v[c];
        if (v >= 0 && v < V) ++v2c_ofs[v + 1];
    }
    for (int v = 0; v < V; ++v) v2c_ofs[v + 1] += v2c_ofs[v];
    v2c_idx.resize(C);
    {
        std::vector<int> cur = v2c_ofs;
        for (int c = 0; c < C; ++c) {
            int v = c2v[c];
            if (v >= 0 && v < V) v2c_idx[cur[v]++] = c;
        }
    }

    // --- 3. v2c_any: one corner per vertex ---
    v2c_any.assign(V, INVALID);
    for (int v = 0; v < V; ++v) {
        int b = v2c_ofs[v];
        int e = v2c_ofs[v + 1];
        if (b < e) v2c_any[v] = v2c_idx[b];
    }

    // --- 4. Opposite corners (c_opp) via edge hash ---
    c_opp.assign(C, INVALID);
    std::unordered_map<EdgeKey, int, EdgeHash> edge_map;
    edge_map.reserve(C * 2);

    for (int l = 0; l < L; ++l) {
        int b = l2c_ofs[l];
        int e = l2c_ofs[l + 1];
        for (int c = b; c < e; ++c) {
            int v0 = c2v[c];
            int v1 = c2v[c2v[c_next[c]] ? c_next[c] : INVALID];  // sanity
            if (v0 == INVALID || v1 == INVALID) continue;

            EdgeKey key{v1, v0};  // reversed orientation for match
            auto it = edge_map.find(key);
            if (it == edge_map.end()) {
                edge_map[{v0, v1}] = c;
            } else {
                int d = it->second;
                c_opp[c] = d;
                c_opp[d] = c;
                edge_map.erase(it);
            }
        }
    }
}

// ---------- small 2D helpers ----------
inline double crossz(const Vec2& a, const Vec2& b, const Vec2& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}
inline double area2(const std::vector<Vec2>& poly) {
    double A = 0;
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = poly[i];
        const auto& q = poly[(i + 1) % n];
        A += p.x * q.y - p.y * q.x;
    }
    return A;
}
inline bool is_ccw(const std::vector<Vec2>& poly) { return area2(poly) > 0; }

inline bool point_in_tri(const Vec2& p, const Vec2& a, const Vec2& b,
                         const Vec2& c) {
    double c1 = crossz(a, b, p), c2 = crossz(b, c, p), c3 = crossz(c, a, p);
    bool has_neg = (c1 < 0) || (c2 < 0) || (c3 < 0);
    bool has_pos = (c1 > 0) || (c2 > 0) || (c3 > 0);
    return !(has_neg && has_pos);
}

inline void prune_collinear(std::vector<int>& loop, const std::vector<Vec2>& P,
                            double eps = 1e-12) {
    if (loop.size() <= 3) return;
    std::vector<int> out;
    out.reserve(loop.size());
    for (size_t i = 0; i < loop.size(); ++i) {
        int ia = loop[(i + loop.size() - 1) % loop.size()];
        int ib = loop[i];
        int ic = loop[(i + 1) % loop.size()];
        if (std::fabs(crossz(P[ia], P[ib], P[ic])) > eps) out.push_back(ib);
    }
    if (out.size() >= 3) loop.swap(out);
}

// ---------- face plane + projection ----------
inline Vec3 newell(const SurfaceMesh* mesh, const std::vector<int>& r) {
    const Vec3* positions = mesh->vertices.data<Vec3>("position");
    double nx = 0, ny = 0, nz = 0;
    size_t n = r.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = positions[r[i]];
        const auto& q = (i + 1 == n) ? positions[r[0]] : positions[r[i + 1]];
        nx += (p.y - q.y) * (p.z + q.z);
        ny += (p.z - q.z) * (p.x + q.x);
        nz += (p.x - q.x) * (p.y + q.y);
    }
    double L = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (L == 0) return {0, 0, 1};
    return {float(nx / L), float(ny / L), float(nz / L)};
}

inline void basis_from_n(const Vec3& n, Vec3& t, Vec3& b) {
    Vec3 a = (std::fabs(n.z) < 0.9) ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    Vec3 tx{a.y * n.z - a.z * n.y, a.z * n.x - a.x * n.z,
            a.x * n.y - a.y * n.x};
    double L = std::sqrt(tx.x * tx.x + tx.y * tx.y + tx.z * tx.z);
    if (L == 0) tx = {1, 0, 0}, L = 1;
    t = {float(tx.x / L), float(tx.y / L), float(tx.z / L)};
    b = {n.y * t.z - n.z * t.y, n.z * t.x - n.x * t.z, n.x * t.y - n.y * t.x};
}
inline Vec2 proj(const Vec3& p, const Vec3& p0, const Vec3& t, const Vec3& b) {
    Vec3 d{p.x - p0.x, p.y - p0.y, p.z - p0.z};
    return {d.x * t.x + d.y * t.y + d.z * t.z,
            d.x * b.x + d.y * b.y + d.z * b.z};
}

// ---------- hole bridging (rightmost from each hole) ----------
inline std::vector<int> bridge_holes(std::vector<int> outer,
                                     std::vector<std::vector<int>> holes,
                                     const std::vector<Vec2>& P) {
    auto insert_path = [&](std::vector<int>& poly, size_t pos,
                           const std::vector<int>& path) {
        poly.insert(poly.begin() + pos, path.begin(), path.end());
    };

    for (auto& H : holes) {
        // rightmost (max x, tiebreak min y)
        int hr = H[0];
        size_t hr_k = 0;
        for (size_t k = 1; k < H.size(); ++k) {
            int v = H[k];
            if (P[v].x > P[hr].x || (P[v].x == P[hr].x && P[v].y < P[hr].y)) {
                hr = v;
                hr_k = k;
            }
        }

        int best = -1;
        double bestX = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < outer.size(); ++i) {
            int v = outer[i];
            if (P[v].x <= P[hr].x) continue;

            // visibility test vs outer edges
            bool ok = true;
            const Vec2 U = P[hr], V = P[v];
            auto orient = [&](const Vec2& u, const Vec2& v, const Vec2& w) {
                double s = crossz(u, v, w);
                return (s > 0) - (s < 0);
            };
            auto onSeg = [&](const Vec2& u, const Vec2& v, const Vec2& w) {
                return std::min(u.x, v.x) <= w.x && w.x <= std::max(u.x, v.x) &&
                       std::min(u.y, v.y) <= w.y && w.y <= std::max(u.y, v.y);
            };
            for (size_t e = 0; e < outer.size(); ++e) {
                int a = outer[e], b = outer[(e + 1) % outer.size()];
                if (a == v || b == v) continue;
                const Vec2& A = P[a];
                const Vec2& B = P[b];
                int o1 = orient(U, V, A), o2 = orient(U, V, B);
                int o3 = orient(A, B, U), o4 = orient(A, B, V);
                bool inter = (o1 != o2 && o3 != o4);
                if (!inter && o1 == 0 && onSeg(U, V, A)) inter = true;
                if (!inter && o2 == 0 && onSeg(U, V, B)) inter = true;
                if (!inter && o3 == 0 && onSeg(A, B, U)) inter = true;
                if (!inter && o4 == 0 && onSeg(A, B, V)) inter = true;
                if (inter) {
                    ok = false;
                    break;
                }
            }
            if (ok && P[v].x < bestX) {
                best = v;
                bestX = P[v].x;
            }
        }
        if (best == -1) {
            // fallback: nearest outer
            double d2_best = std::numeric_limits<double>::infinity();
            for (int v : outer) {
                double dx = P[v].x - P[hr].x, dy = P[v].y - P[hr].y,
                       d2 = dx * dx + dy * dy;
                if (d2 < d2_best) {
                    d2_best = d2;
                    best = v;
                }
            }
        }

        // splice: best -> hole (from hr CW) -> best
        size_t pos = 0;
        while (pos < outer.size() && outer[pos] != best) ++pos;
        std::vector<int> path;
        path.reserve(H.size() + 2);
        path.push_back(best);
        for (size_t s = 0; s < H.size(); ++s)
            path.push_back(H[(hr_k + s) % H.size()]);
        path.push_back(best);
        insert_path(outer, (pos + 1) % (outer.size() + 1), path);

        // compact (remove duplicated consecutive bests)
        std::vector<int> compact;
        compact.reserve(outer.size());
        for (size_t i = 0; i < outer.size(); ++i) {
            if (i && outer[i] == outer[i - 1]) continue;
            compact.push_back(outer[i]);
        }
        outer.swap(compact);
    }
    return outer;
}

// ---------- ear clipping on simple polygon (indices into P) ----------
inline void earclip(const std::vector<Vec2>& P, std::vector<int> loop,
                    std::vector<std::array<int, 3>>& outTris) {
    prune_collinear(loop, P);
    if (loop.size() < 3) return;

    // enforce CCW
    {
        std::vector<Vec2> tmp;
        tmp.reserve(loop.size());
        for (int i : loop) tmp.push_back(P[i]);
        if (!is_ccw(tmp)) std::reverse(loop.begin(), loop.end());
    }

    std::vector<int> V = loop;
    size_t guard = 0, limit = loop.size() * loop.size();
    while (V.size() > 3 && guard++ < limit) {
        bool clipped = false;
        for (size_t i = 0; i < V.size(); ++i) {
            int ia = V[(i + V.size() - 1) % V.size()];
            int ib = V[i];
            int ic = V[(i + 1) % V.size()];
            const auto& A = P[ia];
            const auto& B = P[ib];
            const auto& C = P[ic];
            if (crossz(A, B, C) <= 0) continue;  // reflex

            bool contains = false;
            for (size_t k = 0; k < V.size(); ++k) {
                if (k == i || k == (i + 1) % V.size() ||
                    k == (i + V.size() - 1) % V.size())
                    continue;
                if (point_in_tri(P[V[k]], A, B, C)) {
                    contains = true;
                    break;
                }
            }
            if (contains) continue;

            outTris.push_back({ia, ib, ic});
            V.erase(V.begin() + i);
            clipped = true;
            break;
        }
        if (!clipped) {
            // numeric fallback
            outTris.push_back({V[0], V[1], V[2]});
            V.erase(V.begin() + 1);
        }
    }
    if (V.size() == 3) outTris.push_back({V[0], V[1], V[2]});
}

inline std::vector<std::vector<int>> gatherFaceRings(const SurfaceMesh* mesh, int f) {
    const int ls = mesh->f2l_ofs[f];
    const int le = mesh->f2l_ofs[f + 1];

    std::vector<std::vector<int>> rings;
    rings.reserve(std::max(0, le - ls));

    // Build rings from loops
    for (int l = ls; l < le; ++l) {
        auto corners = mesh->loop(l).corners();
        std::vector<int> ring;
        ring.reserve(std::size(corners));
        std::transform(corners.begin(), corners.end(), std::back_inserter(ring),
            [](const Corner& c) { return c.vertex().index(); });
        if ((int)ring.size() >= 3) rings.push_back(std::move(ring));
    }
    if (rings.empty()) return rings;

    // Pick the outer loop as the one with the largest |Newell|
    int outer_idx = 0;
    double outer_len2 = -1.0;
    for (int i = 0; i < (int)rings.size(); ++i) {
        Vec3 n = newell(mesh, rings[i]);
        double len2 = n.x * n.x + n.y * n.y + n.z * n.z;
        if (len2 > outer_len2) {
            outer_len2 = len2;
            outer_idx = i;
        }
    }

    if (outer_idx != 0) {
        std::swap(rings[0], rings[outer_idx]);
    }

    return rings;  // outer first; orientation handled later
}

std::vector<TriangleIndices> HOTFISH_PUBLIC SurfaceMesh::triangulate(bool force_ccw) const {
    auto pos = positions();
    std::vector<TriangleIndices> indices;
    indices.reserve(numFaces() * 6);
    for (int f = 0; f < numFaces(); ++f) {
        // 1) collect rings
        auto rings = gatherFaceRings(this, f);
        if (rings.empty() || rings[0].size() < 3) continue;

        // 2) face plane from outer ring; basis
        std::vector<Vec3> outer3;
        outer3.reserve(rings[0].size());
        for (int v : rings[0]) outer3.push_back(pos[v]);
        Vec3 n = newell(this, rings[0]), t, b;
        basis_from_n(n, t, b);
        Vec3 p0 = outer3[0];

        // 3) compact map global vid -> local id (per face) and project
        size_t total = 0;
        for (auto& r : rings) total += r.size();
        std::unordered_map<int, int> g2l;
        g2l.reserve(total * 2);
        std::vector<int> l2g;
        l2g.reserve(total);

        auto map_vid = [&](int v) {
            auto it = g2l.find(v);
            if (it != g2l.end()) return it->second;
            int lid = (int)l2g.size();
            g2l[v] = lid;
            l2g.push_back(v);
            return lid;
        };

        for (auto& r : rings)
            for (int v : r) (void)map_vid(v);

        std::vector<Vec2> P(l2g.size());
        for (size_t li = 0; li < l2g.size(); ++li)
            P[li] = proj(pos[l2g[li]], p0, t, b);

        // 4) normalize windings + prune
        auto to_local = [&](const std::vector<int>& r) {
            std::vector<int> out;
            out.reserve(r.size());
            for (int v : r) out.push_back(g2l[v]);
            return out;
        };

        std::vector<int> outer = to_local(rings[0]);
        {
            std::vector<Vec2> tmp;
            tmp.reserve(outer.size());
            for (int i : outer) tmp.push_back(P[i]);
            if (!is_ccw(tmp)) std::reverse(outer.begin(), outer.end());
            prune_collinear(outer, P);
        }

        std::vector<std::vector<int>> holes;
        holes.reserve(rings.size() - 1);
        for (size_t h = 1; h < rings.size(); ++h) {
            auto H = to_local(rings[h]);
            std::vector<Vec2> tmp;
            tmp.reserve(H.size());
            for (int i : H) tmp.push_back(P[i]);
            if (is_ccw(tmp)) std::reverse(H.begin(), H.end());  // holes CW
            prune_collinear(H, P);
            if (H.size() >= 3) holes.push_back(std::move(H));
        }

        // 5) bridge holes -> simple loop
        std::vector<int> loop = bridge_holes(outer, holes, P);

        // 6) ear-clip
        std::vector<std::array<int, 3>> local_tris;
        earclip(P, loop, local_tris);

        // 7) map local -> global and append (optional consistent winding)
        // We already enforced CCW in the face plane; if you want backface
        // culling to be consistent in world space, you could flip by a global
        // rule here.
        for (auto& tri : local_tris)
            indices.push_back({l2g[tri[0]], l2g[tri[1]], l2g[tri[2]]});
    }
    return indices;
}

}  // namespace hotfish::geom
