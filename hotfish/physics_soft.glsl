// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "closest_features.glsl"

// A feature consists of four vertices, partitioned 1+3 or 2+2. Bound the
// speed of any two barycentric witnesses by the fastest relative endpoint
// pair. This also removes common translation from the advancement bound.
void featureContact(uvec4 ids, uvec2 bodies, bool edges, float gap, float friction) {
    vec3 start[4], delta[4];
    bool swept = (pc.steps.w & CONTINUOUS) != 0;
    for (uint i = 0; i < 4; ++i) {
        start[i] = state.values[vertexState(ids[i])].xyz;
        delta[i] = vertex(ids[i])-start[i];
    }
    float speed = 0;
    uint split = edges ? 2u : 1u;
    for (uint i = 0; i < split; ++i)
        for (uint j = split; j < 4u; ++j)
            speed = max(speed,length(delta[i]-delta[j]));
    float t = swept && speed > 1e-8 ? 0 : 1;
    for (int step = 0; step <= 96 && t <= 1; ++step) {
        if (step == 96) t = 1; // Endpoint fallback for grazing trajectories.
        vec3 a = start[0]+t*delta[0], b = start[1]+t*delta[1];
        vec3 c = start[2]+t*delta[2], d = start[3]+t*delta[3];
        vec3 wa = vec3(1,0,0), wb;
        vec3 separation, fallback;
        if (edges) {
            float measure;
            vec2 st = edgeParameters(a,b,c,d,measure);
            wa = vec3(1-st.x,st.x,0);
            wb = vec3(1-st.y,st.y,0);
            separation = mix(a,b,st.x)-mix(c,d,st.y);
            fallback = cross(b-a,d-c);
        } else {
            wb = closestTriangle(a,b,c,d);
            separation = a-atTriangle(wb,b,c,d);
            fallback = cross(c-b,d-b);
        }
        float distance = length(separation);
        if (distance > gap+1e-6) {
            if (t >= 1) return;
            t += (distance-gap)/speed;
            continue;
        }
        vec3 axis = distance > 1e-9 ? separation : fallback;
        if (dot(axis,axis) < 1e-22) return;
        uvec4 left = uvec4(ids.x,edges ? ids.y : NONE,NONE,bodies.x);
        uvec4 right = edges ? uvec4(ids.zw,NONE,bodies.y) : uvec4(ids.yzw,bodies.y);
        Contact hit = makeContact(COLLISION,left,wa,right,wb,normalize(axis),gap,friction);
        if (swept && step > 0 && step < 96) hit.wa.w = t;
        appendContact(hit);
        return;
    }
}

// Each boundary vertex and undirected edge has exactly one owner face.
// Test both vertex-face directions and the nine possible edge pairs once.
void facePair(uint i, uint j) {
    uint m = pc.offsets.y+2u*i, n = pc.offsets.y+2u*j;
    uvec4 a = model.words[m], b = model.words[n];
    if (a.w == b.w && (pc.steps.w & SELF_CONTACT) == 0) return;
    vec4 material = modelFloat(m+1u), other = modelFloat(n+1u);
    float gap = material.z+material.y+other.y;
    float friction = pairFriction(material.x,other.x);
    uint first = model.words[m+1u].w, second = model.words[n+1u].w;
    candidateCount += uint(candidateCount != NONE);
    for (uint k = 0; k < 15u && !overflow; ++k) {
        uvec4 ids;
        uvec2 owners = uvec2(a.w,b.w);
        if (k < 6u) {
            uint corner = k%3u;
            if (((k < 3u ? first : second) & (1u<<corner)) == 0) continue;
            ids = k < 3u ? uvec4(a[corner],b.xyz) : uvec4(b[corner],a.xyz);
            if (k >= 3u) owners = owners.yx;
            if (any(equal(ids.xxx,ids.yzw))) continue;
        } else {
            uint p = (k-6u)/3u, q = k%3u;
            if ((first & (8u<<p)) == 0 || (second & (8u<<q)) == 0) continue;
            ids = uvec4(a[p],a[(p+1u)%3u],b[q],b[(q+1u)%3u]);
            if (any(equal(ids.xxyy,ids.zwzw))) continue;
        }
        featureContact(ids,owners,k >= 6u,gap,friction);
    }
}

void queryDeformables(uvec4 trees) {
    for (uint f = 0; f < pc.counts.z && !overflow; ++f) {
        Bounds query = faceBounds(f);
        bool scan = trees.x == trees.y;
        uint end = scan ? pc.counts.z : trees.y;
        for (uint i = scan ? f+1u : trees.x; i < end && !overflow;) {
            uint other = i;
            if (scan) {
                if (!overlaps(query,faceBounds(i))) {
                    ++i;
                    continue;
                }
            } else {
                uvec4 node = searchNode(i);
                if (!overlaps(query,readBounds(i))) {
                    i = node.z;
                    continue;
                }
                other = node.x;
            }
            if (other != NONE && other > f) facePair(f,other);
            ++i;
        }
    }
}
