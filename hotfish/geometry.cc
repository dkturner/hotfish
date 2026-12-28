// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include <unordered_map>

#define HOTFISH_SAUCE
#include <hotfish/hotfish.hpp>
#include <hotfish/geometry.hpp>
#include "geometry_edit_internal.hpp"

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

void HOTFISH_PUBLIC PolygonMesh::rebuildConnectivity() {
    const int INVALID = PolygonMeshData::INVALID;
    const int V = static_cast<int>(vertices.size());
    const int C = static_cast<int>(corners.size());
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
    auto c2v = this->c2v();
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
    c2e.assign(C, INVALID);
    e2c_first.clear();
    e2c_first.reserve(C / 2 + C / 8);

    for (int l = 0; l < L; ++l) {
        int b = l2c_ofs[l];
        int e = l2c_ofs[l + 1];
        for (int c = b; c < e; ++c) {
            int v0 = c2v[c];
            int v1 = c2v[c_next[c]];
            if (v0 < 0 || v0 >= V || v1 < 0 || v1 >= V) continue;

            EdgeKey key{v1, v0};  // reversed orientation for match
            auto it = edge_map.find(key);
            if (it == edge_map.end()) {
                edge_map[{v0, v1}] = c;
                c2e[c] = e2c_first.size();
                e2c_first.push_back(c);
            } else {
                int d = it->second;
                c_opp[c] = d;
                c_opp[d] = c;
                c2e[c] = c2e[d];
                edge_map.erase(it);
            }
        }
    }
    edges.resize(static_cast<int>(e2c_first.size()));
}

static inline float crossz(const Vec2f& a, const Vec2f& b, const Vec2f& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

static inline float area2(const std::vector<Vec2f>& poly) {
    float A = 0;
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = poly[i];
        const auto& q = poly[(i + 1) % n];
        A += p.x * q.y - p.y * q.x;
    }
    return A;
}

static inline float area2(const Vec2f& a, const Vec2f& b, const Vec2f& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

static inline bool is_ccw(const std::vector<Vec2f>& poly) { return area2(poly) > 0; }

static inline bool is_ccw_poly(const std::vector<int>& loop,
                               const std::vector<Vec2f>& P, float eps = 1e-7) {
    float A = 0;
    int n = (int)loop.size();
    for (int i = 0; i < n; i++) {
        const Vec2f &p = P[loop[i]], &q = P[loop[(i + 1) % n]];
        A += (p.x * q.y - q.x * p.y);
    }
    return A > eps;
}

static inline bool near_zero(float x, float eps = 1e-7) {
    return std::abs(x) <= eps;
}

static inline void basis_from_n(const Vec3f& n, Vec3f& t, Vec3f& b) {
    Vec3f a = (std::fabs(n.z) < 0.9) ? Vec3f{0, 0, 1} : Vec3f{1, 0, 0};
    Vec3f tx{a.y * n.z - a.z * n.y, a.z * n.x - a.x * n.z,
            a.x * n.y - a.y * n.x};
    float L = std::sqrt(tx.x * tx.x + tx.y * tx.y + tx.z * tx.z);
    if (L == 0) tx = {1, 0, 0}, L = 1;
    t = {tx.x / L, tx.y / L, tx.z / L};
    b = {n.y * t.z - n.z * t.y, n.z * t.x - n.x * t.z, n.x * t.y - n.y * t.x};
}

static inline Vec2f proj(const Vec3f& p, const Vec3f& p0, const Vec3f& t,
                        const Vec3f& b) {
    Vec3f d{p.x - p0.x, p.y - p0.y, p.z - p0.z};
    return {d.x * t.x + d.y * t.y + d.z * t.z,
            d.x * b.x + d.y * b.y + d.z * b.z};
}

static inline bool point_in_tri(const Vec2f& p, const Vec2f& a, const Vec2f& b,
                         const Vec2f& c) {
    float c1 = crossz(a, b, p), c2 = crossz(b, c, p), c3 = crossz(c, a, p);
    bool has_neg = (c1 < 0) || (c2 < 0) || (c3 < 0);
    bool has_pos = (c1 > 0) || (c2 > 0) || (c3 > 0);
    return !(has_neg && has_pos);
}

static inline bool point_in_poly(const Vec2f& p, const std::vector<Vec2f>& poly) {
    const int n = poly.size();
    bool intersect = false;
    for (int i = 0; i < n; ++ i) {
        int j = (i + 1 == n) ? 0 : i + 1;
        if (std::abs(poly[i].y - poly[j].y) < 1e-12f) continue;
        float s = (poly[i].y - p.y) / (poly[i].y - poly[j].y);
        if (s < 0 || s > 1) continue;
        if (poly[i].x - p.x > s * (poly[i].x - poly[j].x)) continue;
        intersect = !intersect;
    }
    return intersect;
}

static inline bool segments_strictly_intersect(const Vec2f& a, const Vec2f& b,
                                               const Vec2f& c, const Vec2f& d,
                                               float eps = 1e-7) {
    auto s1 = area2(a, b, c), s2 = area2(a, b, d), s3 = area2(c, d, a),
         s4 = area2(c, d, b);
    if ((s1 > eps && s2 < -eps) || (s1 < -eps && s2 > eps)) {
        if ((s3 > eps && s4 < -eps) || (s3 < -eps && s4 > eps)) return true;
    }
    return false;
}

// ------------------ triangulation ------------------------------------------------

using QuadTriangles = std::array<Vec3i, 2>;

static std::optional<QuadTriangles> splitQuad(const PolygonMesh& mesh, int face) noexcept {
    const int loop = mesh.p2l_ofs[face], first = mesh.l2c_ofs[loop];
    if (mesh.p2l_ofs[face + 1] != loop + 1 || mesh.l2c_ofs[loop + 1] - first != 4)
        return std::nullopt;

    const auto* vertices = mesh.c2v() + first;
    auto point = [&](int i) {
        const auto& p = mesh.positions()[vertices[i]];
        return linalg::Vec3<double>{p.x, p.y, p.z};
    };
    const auto a = point(0), b = point(1), c = point(2), d = point(3);
    // The cross product of the diagonals is the area normal. Test the
    // winding in its projection, but keep the actual 3D corners of both
    // triangles. A concave quad has only one interior diagonal.
    const auto ac = c - a, bd = d - b;
    const auto normal = cross(ac, bd);
    const bool splitAC = dot(normal, cross(b - a, ac)) > 0 && dot(normal, cross(ac, d - a)) > 0;
    const bool splitBD = dot(normal, cross(a - d, b - d)) > 0 && dot(normal, cross(c - b, bd)) > 0;
    if (!splitAC && !splitBD) return std::nullopt;

    // Prefer the shorter diagonal. Break ties by vertex identity so that
    // reversing the winding of a twisted face preserves its surface.
    const auto keyAC = std::pair{dot(ac, ac), std::min(vertices[0], vertices[2])};
    const auto keyBD = std::pair{dot(bd, bd), std::min(vertices[1], vertices[3])};
    if (splitAC && (!splitBD || keyAC < keyBD))
        return QuadTriangles{{{first, first + 1, first + 2}, {first, first + 2, first + 3}}};
    return QuadTriangles{{{first + 3, first, first + 1}, {first + 1, first + 2, first + 3}}};
}

bool detail::triangulateQuad(const PolygonMesh& mesh, int face, TriangulationMap& result) {
    const auto split = splitQuad(mesh, face);
    if (!split) return false;
    result.triangles.insert(result.triangles.end(), split->begin(), split->end());
    result.polyIndices.insert(result.polyIndices.end(), 2, face);
    return true;
}

inline void prune_collinear(std::vector<int>& loop, const std::vector<Vec2f>& P, float eps = 1e-7) {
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

inline Vec3f newell(const PolygonMesh* mesh, const std::vector<int>& r) {
    const Vec3f* positions = mesh->positions();
    const int* c2v = mesh->c2v();
    double nx = 0, ny = 0, nz = 0;
    size_t n = r.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = positions[c2v[r[i]]];
        const auto& q = (i + 1 == n) ? positions[c2v[r[0]]] : positions[c2v[r[i + 1]]];
        nx += (p.y - q.y) * (p.z + q.z);
        ny += (p.z - q.z) * (p.x + q.x);
        nz += (p.x - q.x) * (p.y + q.y);
    }
    double L = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (L == 0) return {0, 0, 1};
    return {float(nx / L), float(ny / L), float(nz / L)};
}

// ---------- hole bridging (rightmost from each hole) ----------
static void sanitize_ring(std::vector<int>& loop, const std::vector<Vec2f>& P, float eps = 1e-7) {
    // drop repeated closing vertex
    if (loop.size() >= 2 && loop.front() == loop.back()) loop.pop_back();

    // drop consecutive duplicates
    std::vector<int> tmp;
    tmp.reserve(loop.size());
    for (int i = 0; i < (int)loop.size(); ++i) {
        if (i == 0 || loop[i] != loop[i - 1]) tmp.push_back(loop[i]);
    }
    loop.swap(tmp);

    // drop nearly collinear vertices
    if (loop.size() >= 3) {
        std::vector<int> keep;
        keep.reserve(loop.size());
        int n = (int)loop.size();
        for (int i = 0; i < n; ++i) {
            int a = loop[(i + n - 1) % n], b = loop[i], c = loop[(i + 1) % n];
            float A = std::abs(area2(P[a], P[b], P[c]));
            if (A > eps) keep.push_back(b);
        }
        loop.swap(keep);
    }
}

static int rightmost_vertex(const std::vector<int>& loop,
                            const std::vector<Vec2f>& P) {
    int k = 0;
    for (int i = 1; i < (int)loop.size(); ++i) {
        const Vec2f& pi = P[loop[i]];
        const Vec2f& pk = P[loop[k]];
        if (pi.x > pk.x || (pi.x == pk.x && pi.y < pk.y)) k = i;
    }
    return k;
}

static bool visible_to_outer(const Vec2f& h, const Vec2f& v,
                             const std::vector<int>& merged,
                             const std::vector<Vec2f>& P) {
    // Check segment (h,v) doesn’t strictly intersect any edge of 'merged'
    int n = (int)merged.size();
    for (int i = 0; i < n; ++i) {
        int a = merged[i], b = merged[(i + 1) % n];
        if (P[a].x == h.x && P[a].y == h.y) continue;
        if (P[b].x == h.x && P[b].y == h.y) continue;
        if (P[a].x == v.x && P[a].y == v.y) continue;
        if (P[b].x == v.x && P[b].y == v.y) continue;
        if (segments_strictly_intersect(h, v, P[a], P[b])) return false;
    }
    return true;
}

// merged: CCW outer polygon (vertex indices into P)
// hole  : CW hole polygon
// mk    : index into 'merged' where we attach
// hk    : index into 'hole' where we attach
static void splice_bridge(std::vector<int>& merged,
                          const std::vector<int>& hole, int mk, int hk) {
    std::vector<int> out;
    out.reserve(merged.size() + hole.size() + 3);

    // 1) merged up to mk (inclusive)
    for (int i = 0; i <= mk; ++i) out.push_back(merged[i]);

    // 2) bridge into the hole at hk
    out.push_back(hole[hk]);

    // 3) walk hole CW from hk+1 back to hk (excluding hk)
    for (int i = (hk + 1) % hole.size(); i != hk; i = (i + 1) % hole.size())
        out.push_back(hole[i]);

    // 4) revisit the entry vertex to close the tunnel
    out.push_back(hole[hk]);

    // 5) bridge back to the same merged vertex
    out.push_back(merged[mk]);

    // 6) continue with the remainder of merged
    for (int i = mk + 1; i < (int)merged.size(); ++i) out.push_back(merged[i]);

    // 7) remove only *consecutive* duplicates (keeps the intentional mk and hk
    // pairs)
    std::vector<int> clean;
    clean.reserve(out.size());
    for (int i = 0; i < (int)out.size(); ++i) {
        if (i == 0 || out[i] != out[i - 1]) clean.push_back(out[i]);
    }
    merged.swap(clean);
}

inline std::vector<int> bridge_holes(std::vector<int> outer_ccw,
                                     std::vector<std::vector<int>> holes_cw,
                                     const std::vector<Vec2f>& P) {
    // Start with CCW simple polygon
    std::vector<int> merged = std::move(outer_ccw);

    // For each hole (CW), connect its rightmost vertex to a visible vertex on
    // 'merged'
    for (auto& H : holes_cw) {
        if (H.size() < 3) continue;
        int hk = rightmost_vertex(H, P);
        const Vec2f& Hk = P[H[hk]];

        // pick candidate merged vertex with max x that is visible
        int mk_best = -1;
        float best_dx = -1e45;

        for (int mk = 0; mk < (int)merged.size(); ++mk) {
            const Vec2f& V = P[merged[mk]];
            if (V.x + 1e-12 < Hk.x) continue;  // prefer rightward or align
            if (!visible_to_outer(Hk, V, merged, P)) continue;

            float dx = V.x - Hk.x;
            if (dx > best_dx) {
                best_dx = dx;
                mk_best = mk;
            }
        }

        // Fallback: if none visible to the right, relax to any visible
        if (mk_best < 0) {
            for (int mk = 0; mk < (int)merged.size(); ++mk) {
                const Vec2f& V = P[merged[mk]];
                if (!visible_to_outer(Hk, V, merged, P)) continue;
                mk_best = mk;
                break;
            }
        }

        // If still nothing (extreme degeneracy), pick the nearest that doesn’t
        // intersect
        if (mk_best < 0) {
            float best_d2 = 1e45;
            for (int mk = 0; mk < (int)merged.size(); ++mk) {
                const Vec2f& V = P[merged[mk]];
                if (!visible_to_outer(Hk, V, merged, P)) continue;
                float d2 =
                    (V.x - Hk.x) * (V.x - Hk.x) + (V.y - Hk.y) * (V.y - Hk.y);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    mk_best = mk;
                }
            }
        }

        // splice
        splice_bridge(merged, H, mk_best, hk);

        // keep polygon CCW and simple via sanitization
        sanitize_ring(merged, P);
        if (!is_ccw_poly(merged, P))
            std::reverse(merged.begin(), merged.end());
    }
    return merged;
}

// ---------- ear clipping on simple polygon (indices into P) ----------
static inline void earclip_ccw(const std::vector<Vec2f>& P,
                        std::vector<int> loop,  // will be modified
                        std::vector<std::array<int, 3>>& outTris,
                        float eps = 1e-7) {
    prune_collinear(loop, P, eps);
    if (loop.size() < 3) return;

    // Enforce CCW polygon winding in 2D
    if (!is_ccw_poly(loop, P, eps)) std::reverse(loop.begin(), loop.end());

    // Working index list
    std::vector<int> V = loop;
    int n = (int)V.size();
    int guard = 0, max_guard = 4 * n;

    auto convex_ccw = [&](int i0, int i1, int i2) {
        return area2(P[i0], P[i1], P[i2]) > eps;
    };

    while (n >= 3 && guard++ < max_guard) {
        bool clipped = false;

        for (int k = 0; k < n; ++k) {
            int i0 = V[(k + n - 1) % n];
            int i1 = V[k];
            int i2 = V[(k + 1) % n];

            // Must be a CCW (convex) corner
            float A = area2(P[i0], P[i1], P[i2]);
            if (A <= eps) continue;  // reflex or degenerate

            // Check that no other polygon vertex lies inside the ear triangle
            bool contains = false;
            for (int m = 0; m < n; ++m) {
                int im = V[m];
                if (im == i0 || im == i1 || im == i2) continue;
                if (point_in_tri(P[im], P[i0], P[i1], P[i2])) {
                    contains = true;
                    break;
                }
            }
            if (contains) continue;

            // Emit CCW triangle; double-check & fix orientation just in case
            if (A > 0)
                outTris.push_back({i0, i1, i2});
            else
                outTris.push_back(
                    {i0, i2, i1});  // shouldn’t happen after checks

            // Remove ear tip
            V.erase(V.begin() + k);
            --n;
            clipped = true;
            break;
        }

        if (!clipped) {
            // Stuck due to numeric degeneracy: drop one nearly-collinear vertex
            // and continue
            bool dropped = false;
            for (int k = 0; k < n; ++k) {
                int i0 = V[(k + n - 1) % n];
                int i1 = V[k];
                int i2 = V[(k + 1) % n];
                if (std::abs(area2(P[i0], P[i1], P[i2])) <= eps) {
                    V.erase(V.begin() + k);
                    --n;
                    dropped = true;
                    break;
                }
            }
            if (!dropped) {
                // Final safety: fan triangulate remaining polygon with CCW
                // guard
                for (int k = 1; k + 1 < n; ++k) {
                    float A = area2(P[V[0]], P[V[k]], P[V[k + 1]]);
                    if (A >= 0)
                        outTris.push_back({V[0], V[k], V[k + 1]});
                    else
                        outTris.push_back({V[0], V[k + 1], V[k]});
                }
                return;
            }
        }
    }

    if (n == 3) {
        float A = area2(P[V[0]], P[V[1]], P[V[2]]);
        if (A >= 0)
            outTris.push_back({V[0], V[1], V[2]});
        else
            outTris.push_back({V[0], V[2], V[1]});
    }
}

inline std::vector<std::vector<int>> gatherFaceRings(const PolygonMesh* mesh, int p) {
    const int ls = mesh->p2l_ofs[p];
    const int le = mesh->p2l_ofs[p + 1];

    std::vector<std::vector<int>> rings;
    rings.reserve(std::max(0, le - ls));

    // Build rings from loops
    for (int l = ls; l < le; ++l) {
        auto corners = mesh->loop(l).corners();
        std::vector<int> ring;
        ring.reserve(std::size(corners));
        std::transform(corners.begin(), corners.end(), std::back_inserter(ring),
            [](const Corner& c) { return c.index(); });
        if ((int)ring.size() >= 3) rings.push_back(std::move(ring));
    }
    if (rings.empty()) return rings;

    // Pick the outer loop as the one with the largest |Newell|
    int outer_idx = 0;
    double outer_len2 = -1.0;
    for (int i = 0; i < (int)rings.size(); ++i) {
        Vec3f n = newell(mesh, rings[i]);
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

HOTFISH_PUBLIC TriangulationMap PolygonMesh::triangulate(bool force_ccw) const {
    auto pos = positions();
    auto c2v = this->c2v();
    TriangulationMap result;
    auto& [indices, polyIndices] = result;
    indices.reserve(numPolygons() * 6);
    polyIndices.reserve(numPolygons() * 6);
    for (int p = 0; p < numPolygons(); ++p) {
        if (detail::triangulateQuad(*this, p, result)) continue;
        // 1) collect rings
        auto rings = gatherFaceRings(this, p);
        if (rings.empty() || rings[0].size() < 3) continue;
        if (rings.size() == 1 && rings[0].size() == 3) {
            const auto& face = rings[0];
            const auto a = pos[c2v[face[0]]], b = pos[c2v[face[1]]], c = pos[c2v[face[2]]];
            const auto n = cross(b - a, c - a);
            if (n.x != 0 || n.y != 0 || n.z != 0) {
                indices.push_back({face[0], face[1], face[2]});
                polyIndices.push_back(p);
            }
            continue;
        }

        // 2) face plane from outer ring; basis
        std::vector<Vec3f> outer3;
        outer3.reserve(rings[0].size());
        for (int v : rings[0]) outer3.push_back(pos[c2v[v]]);
        Vec3f n = newell(this, rings[0]), t, b;
        basis_from_n(n, t, b);
        Vec3f p0 = outer3[0];

        // 3) compact map global vid -> local id (per face) and project
        size_t total = 0;
        for (auto& r : rings) total += r.size();
        std::unordered_map<int, int> g2l;
        g2l.reserve(total * 2);
        std::vector<int> l2g;
        l2g.reserve(total);

        for (auto& r : rings) {
            for (int v : r) {
                auto it = g2l.find(v);
                if (it == g2l.end()) {
                    int lid = (int)l2g.size();
                    g2l[v] = lid;
                    l2g.push_back(v);
                }
            };
        }

        std::vector<Vec2f> P(l2g.size());
        for (size_t li = 0; li < l2g.size(); ++li)
            P[li] = proj(pos[c2v[l2g[li]]], p0, t, b);
        // Map the face's bounding box to the unit square, so the clipping tolerances are relative to the
        // face: otherwise a small face (such as a finely subdivided one, in meters) reads as collinear
        // and loses triangles. Scaling each axis keeps orientation, collinearity and containment.
        {
            Vec2f lo = P[0], hi = P[0];
            for (const auto& q : P) {
                lo = {std::min(lo.x, q.x), std::min(lo.y, q.y)};
                hi = {std::max(hi.x, q.x), std::max(hi.y, q.y)};
            }
            const float sx = hi.x > lo.x ? 1 / (hi.x - lo.x) : 1, sy = hi.y > lo.y ? 1 / (hi.y - lo.y) : 1;
            for (auto& q : P) q = {(q.x - lo.x) * sx, (q.y - lo.y) * sy};
        }

        // 4) normalize windings + prune
        auto to_local = [&](const std::vector<int>& r) {
            std::vector<int> out;
            out.reserve(r.size());
            for (int v : r) out.push_back(g2l[v]);
            return out;
        };

        std::vector<int> outer = to_local(rings[0]);
        {
            std::vector<Vec2f> tmp;
            tmp.reserve(outer.size());
            for (int i : outer) tmp.push_back(P[i]);
            if (!is_ccw(tmp)) std::reverse(outer.begin(), outer.end());
            prune_collinear(outer, P);
        }

        std::vector<std::vector<int>> holes;
        holes.reserve(rings.size() - 1);
        for (size_t h = 1; h < rings.size(); ++h) {
            auto H = to_local(rings[h]);
            std::vector<Vec2f> tmp;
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
        earclip_ccw(P, loop, local_tris);

        // 7) map local -> global and append (optional consistent winding)
        // We already enforced CCW in the face plane; if you want backface
        // culling to be consistent in world space, you could flip by a global
        // rule here.
        for (auto& tri : local_tris) {
            indices.push_back({l2g[tri[0]], l2g[tri[1]], l2g[tri[2]]});
            polyIndices.push_back(p);
        }
    }
    return result;
}

// -------------------------- normal calculation --------------------------------------

static inline void calcNormals(const PolygonMesh* m, std::vector<Vec3f>* N_p, std::vector<Vec3f>* N_v) {
    std::vector<Vec3f> N_poly;
    std::vector<Vec3f> N_vertex;
    auto c2v = m->c2v();
    auto p_normal = m->polygons.data<Vec3f>("normal");
    if (p_normal != nullptr) {
        N_poly = std::vector<Vec3f>(p_normal, p_normal + m->numPolygons());
    } else {
        if (N_p != nullptr)
            N_poly.reserve(m->numPolygons());
    }
    if (N_v != nullptr) N_vertex.resize(m->numVertices());
    for (int p = 0; p < m->numPolygons(); ++p) {
        auto rings = gatherFaceRings(m, p);
        auto N = (p_normal == nullptr) ? newell(m, rings[0]) : p_normal[p];
        if (p_normal == nullptr && N_p != nullptr)
            N_poly.push_back(N);
        if (N_v != nullptr) {
            for (auto& r : rings)
                for (int c : r)
                    N_vertex[c2v[c]] += N;
        }
    }
    for (auto& v : N_vertex)
        v = v.normalized();
    if (N_p != nullptr)
        *N_p = N_poly;
    if (N_v != nullptr)
        *N_v = N_vertex;
}

std::vector<Vec3f> PolygonMesh::calculatePolygonNormals() const {
    std::vector<Vec3f> result;
    calcNormals(this, &result, nullptr);
    return result;
}

std::vector<Vec3f> PolygonMesh::calculateVertexNormals() const {
    std::vector<Vec3f> result;
    calcNormals(this, nullptr, &result);
    return result;
}

std::vector<Vec3f> PolygonMesh::calculateCornerNormals() const {
    if (const auto* normals = corners.data<Vec3f>("normal"))
        return {normals, normals + numCorners()};
    auto c2v = this->c2v();
    std::vector<Vec3f> N_vert, N_poly;
    calcNormals(this, &N_poly, &N_vert);
    auto edgeSharp = edges.data<Boolean>("sharp");
    auto polySharp = polygons.data<Boolean>("sharp");
    std::vector<Vec3f> N_corner;
    N_corner.resize(numCorners());
    for (int p = 0; p < numPolygons(); ++ p) {
        bool sharpPoly = polySharp != nullptr && polySharp[p];
        for (int l = p2l_ofs[p]; l < p2l_ofs[p+1]; ++ l) {
            for (int c = l2c_ofs[l]; c < l2c_ofs[l+1]; ++ c) {
                if (sharpPoly || (edgeSharp && c2e[c] != INVALID && edgeSharp[c2e[c]]))
                    N_corner[c] = N_poly[p];
                else
                    N_corner[c] = N_vert[c2v[c]];
            }
        }
    }
    return N_corner;
}

using Mat3 = linalg::Mat3f;

BoundingVolumeHierarchy<Polygon> PolygonMesh::boundingVolumeHierarchy() const {
    auto allPolys = mapRange(0, numPolygons(),
                             [this](int i) { return Polygon(this, i); });
    return BoundingVolumeHierarchy<Polygon>(
        allPolys.begin(), allPolys.end(),
        [](const Polygon& p) { return p.bbox(); },
        [](const Polygon& p) { return p.centroid(); },
        [](const Polygon& p, const Vec3f& origin, const Vec3f& dir) {
            return p.intersect(origin, dir);
        });
}

std::optional<float> Polygon::intersect(const Vec3f& origin, const Vec3f& dir, float tmax) const noexcept {
    auto pos = m->positions();
    auto c2v = m->c2v();
    if (const auto split = splitQuad(*m, p)) {
        std::optional<float> nearest;
        for (auto [a, b, c] : *split) {
            if (auto t = detail::intersectTriangle(pos[c2v[a]], pos[c2v[b]], pos[c2v[c]],
                                                   origin, dir, nearest.value_or(tmax)))
                nearest = t;
        }
        return nearest;
    }
    auto rings = gatherFaceRings(m, p);
    if (rings.empty() || rings[0].size() < 3) return std::nullopt;

    std::vector<Vec3f> outer3;
    outer3.reserve(rings[0].size());
    for (int v : rings[0]) outer3.push_back(pos[c2v[v]]);
    Vec3f n = newell(m, rings[0]), t, b;
    basis_from_n(n, t, b);
    Vec3f p0 = outer3[0];
    Mat3 Q;
    if (!linalg::inverse(Mat3(t, b, -dir), Q)) return std::nullopt;
    Vec3f stl = Q * (origin - p0);
    if (stl.z < 1e-7f || stl.z >= tmax) return std::nullopt;
    Vec2f pi = Vec2f(stl.x, stl.y);
    std::vector<Vec2f> xy;
    xy.reserve(rings[0].size());
    for (auto& v : outer3) xy.push_back(proj(v, p0, t, b));
    if (!point_in_poly(pi, xy)) return std::nullopt;
    for (int i = 1; i < rings.size(); ++ i) {
        xy.clear(); xy.reserve(rings[i].size());
        for (int v : rings[i]) xy.push_back(proj(pos[c2v[v]], p0, t, b));
        if (point_in_poly(pi, xy)) return std::nullopt;
    }
    return stl.z;
}

}  // namespace hotfish::geom
