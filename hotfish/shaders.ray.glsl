// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

struct HfHit {
    vec3 position, normal, shadingNormal, barycentric;
    float distance, material, instance, primitive, frontFacing, hit;
};

// Parallel rays on a slab boundary must not produce 0 * infinity.
vec2 hfSlab(vec3 o, vec3 d, vec3 lower, vec3 upper) {
    vec2 span = vec2(-3.4e38, 3.4e38);
    for (int i = 0; i < 3; ++i) {
        if (d[i] == 0.) {
            if (o[i] < lower[i] || o[i] > upper[i]) return vec2(1., -1.);
        } else {
            float a = (lower[i]-o[i])/d[i], b = (upper[i]-o[i])/d[i];
            span.x = max(span.x, min(a,b));
            span.y = min(span.y, max(a,b));
        }
    }
    return span;
}

float hfIntersect(uint kind, vec3 lower, vec3 upper, vec3 o, vec3 d,
                  float tMin, float tMax, out vec3 normal) {
    switch (kind) {
        // HF_INTERSECTIONS
        default: return -1.;
    }
}

// The inverse transform maps world rays into object space without
// renormalizing. The parameter remains a world-space distance.
mat3 hfLocal(uint base, vec3 origin, vec3 direction, out vec3 o, out vec3 d) {
    vec4 x = uintBitsToFloat(hfData[base]);
    vec4 y = uintBitsToFloat(hfData[base+1]);
    vec4 z = uintBitsToFloat(hfData[base+2]);
    mat3 normals = mat3(x.xyz, y.xyz, z.xyz);
    o = origin * normals + vec3(x.w, y.w, z.w);
    d = direction * normals;
    return normals;
}

float hfProcedural(uint base, vec3 origin, vec3 direction, float lo, float hi, out vec3 n) {
    uvec4 shape = hfData[base+3];
    vec3 lower = uintBitsToFloat(hfData[shape.x].xyz);
    vec3 upper = uintBitsToFloat(hfData[shape.x+1].xyz);
    vec3 o, d;
    hfLocal(base, origin, direction, o, d);
    vec2 span = hfSlab(o, d, lower, upper);
    if (max(span.x,lo) > min(span.y,hi)) return -1.;
    float t = hfIntersect(shape.y, lower, upper, o, d, lo, hi, n);
    // The surface can coincide with a slab. Roundoff in the intersection
    // and slab calculations can put them a few ULPs apart.
    float slop = 1e-6 * max(1., abs(t));
    return t >= lo && t <= hi && t >= span.x-slop && t <= span.y+slop
        ? clamp(t, span.x, span.y) : -1.;
}

#ifndef HF_RAY_QUERY
// Visit the next intersecting leaf of a threaded tree, skipping entire
// missed subtrees. The cursor is private to this invocation.
int hfNext(inout uint cursor, uint end, vec3 o, vec3 d, float lo, float hi) {
    while (cursor < end) {
        uvec4 a = hfData[cursor], b = hfData[cursor+1];
        vec2 span = hfSlab(o,d,uintBitsToFloat(a.xyz),uintBitsToFloat(b.xyz));
        if (max(span.x,lo) > min(span.y,hi)) {
            cursor = a.w;
        } else {
            cursor += 2;
            if (b.w != 0) return int(b.w)-1;
        }
    }
    return -1;
}

float hfTriangle(uint base, vec3 o, vec3 d, out vec2 uv) {
    vec3 a = uintBitsToFloat(hfData[base].xyz);
    vec3 e = uintBitsToFloat(hfData[base+1].xyz) - a;
    vec3 f = uintBitsToFloat(hfData[base+2].xyz) - a;
    vec3 p = cross(d,f), q = cross(o-a,e);
    float det = dot(e,p);
    if (det == 0.) return -1.;
    uv = vec2(dot(o-a,p),dot(d,q))/det;
    if (min(uv.x,uv.y) < 0. || uv.x+uv.y > 1.) return -1.;
    return dot(f,q)/det;
}
#endif

vec3 hfVertexNormal(uint bits) {
    vec2 xy = unpackSnorm2x16(bits);
    vec3 n = vec3(xy, 1. - abs(xy.x) - abs(xy.y));
    n.xy -= clamp(-n.z, 0., 1.) * mix(vec2(-1.), vec2(1.), greaterThanEqual(xy,vec2(0.)));
    return normalize(n);
}

HfHit hfQuery(vec3 origin, vec3 direction, float lo, float hi, uint mask, bool anyHit) {
    HfHit result = HfHit(vec3(0.),vec3(0.),vec3(0.),vec3(0.),hi,-1.,-1.,-1.,0.,0.);
    float len = length(direction);
    if (!(len > 0. && hi > lo && lo >= 0.) || isinf(len) || isinf(hi) ||
        any(isnan(origin)) || any(isinf(origin))) return result;
    direction /= len;
    uint instance = 0, primitive = 0;
    vec2 uv = vec2(0.);
    float best = hi;
    vec3 localNormal = vec3(0.);
#ifdef HF_RAY_QUERY
    if (all(equal(hfData[0].xy,uvec2(0)))) return result;
    rayQueryEXT query;
    uint flags = anyHit ? gl_RayFlagsTerminateOnFirstHitEXT : 0u;
    rayQueryInitializeEXT(query, accelerationStructureEXT(hfData[0].xy), flags, mask,
                          origin, lo, direction, hi);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query,false) == gl_RayQueryCandidateIntersectionAABBEXT) {
            uint index = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,false));
            vec3 normal;
            float t = hfProcedural(1+5*index, origin, direction, lo, hi, normal);
            if (t >= lo && (rayQueryGetIntersectionTypeEXT(query,true) == gl_RayQueryCommittedIntersectionNoneEXT ||
                             t < rayQueryGetIntersectionTEXT(query,true))) {
                rayQueryGenerateIntersectionEXT(query,t);
                localNormal = normal;
            }
        }
    }
    uint kind = rayQueryGetIntersectionTypeEXT(query,true);
    if (kind == gl_RayQueryCommittedIntersectionNoneEXT) return result;
    result.hit = 1.;
    if (anyHit) return result;
    instance = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query,true));
    primitive = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,true));
    if (kind == gl_RayQueryCommittedIntersectionTriangleEXT)
        uv = rayQueryGetIntersectionBarycentricsEXT(query,true);
    best = rayQueryGetIntersectionTEXT(query,true);
#else
    uint top = hfData[0].z;
    for (;;) {
        int index = hfNext(top,hfData[0].w,origin,direction,lo,best);
        if (index < 0) break;
        uint base = 1+5*uint(index);
        uvec4 shape = hfData[base+3];
        if ((shape.w & mask) == 0) continue;
        if (shape.y != 0) {
            vec3 normal;
            float t = hfProcedural(base,origin,direction,lo,hi,normal);
            if (t >= lo && t <= best) {
                result.hit = 1.;
                if (anyHit) return result;
                best = t;
                instance = uint(index);
                primitive = 0;
                localNormal = normal;
            }
        } else {
            vec3 o, d;
            hfLocal(base,origin,direction,o,d);
            uvec2 tree = hfData[base+4].xy;
            for (;;) {
                int triangle = hfNext(tree.x,tree.y,o,d,lo,best);
                if (triangle < 0) break;
                vec2 bary;
                float t = hfTriangle(shape.x+3*uint(triangle),o,d,bary);
                if (t >= lo && t <= best) {
                    result.hit = 1.;
                    if (anyHit) return result;
                    best = t;
                    uv = bary;
                    instance = uint(index);
                    primitive = uint(triangle);
                }
            }
        }
    }
    if (result.hit == 0.) return result;
#endif
    uint base = 1+5*instance;
    uvec4 shape = hfData[base+3];
    vec3 o, d;
    mat3 normals = hfLocal(base,origin,direction,o,d);
    if (shape.y == 0) {
        uint first = shape.x + 3*primitive;
        vec3 a = uintBitsToFloat(hfData[first].xyz);
        localNormal = cross(uintBitsToFloat(hfData[first+1].xyz)-a, uintBitsToFloat(hfData[first+2].xyz)-a);
        if (hfData[base+4].z != 0) localNormal = -localNormal;
        result.barycentric = vec3(1.-uv.x-uv.y,uv);
        uvec3 packedNormals = uvec3(hfData[first].w, hfData[first+1].w, hfData[first+2].w);
        if (all(notEqual(packedNormals, uvec3(0x80008000u)))) {
            vec3 n = mat3(hfVertexNormal(packedNormals.x), hfVertexNormal(packedNormals.y),
                          hfVertexNormal(packedNormals.z)) * result.barycentric;
            if (dot(n,n) > 1e-12) result.shadingNormal = normalize(normals * n);
        }
    }
    result.position = origin + best*direction;
    result.normal = normalize(normals * localNormal);
    if (dot(result.shadingNormal,result.shadingNormal) == 0.) result.shadingNormal = result.normal;
    if (dot(result.shadingNormal,result.normal) < 0.) result.shadingNormal = -result.shadingNormal;
    result.distance = best;
    result.material = float(shape.z);
    result.instance = float(instance);
    result.primitive = float(primitive);
    result.frontFacing = float(dot(result.normal,direction) < 0.);
    return result;
}

HfHit hfTrace(vec3 origin, vec3 direction, float lo, float hi, uint mask) {
    return hfQuery(origin,direction,lo,hi,mask,false);
}

float hfVisible(vec3 origin, vec3 target, float epsilon, uint mask) {
    vec3 delta = target-origin;
    return 1.-hfQuery(origin,delta,epsilon,length(delta)-epsilon,mask,true).hit;
}
