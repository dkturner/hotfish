// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

// One workgroup per busy world. Ranges can exceed the workgroup width.
shared uint manifoldSize, failed, rigidWaves;
shared uint starts[32], tested[32], candidateTotal;

void schedulePredict(uint lane) {
    if (lane == 0) accumulateJoints();
    exchange();
    for (uint i = lane; i < pc.counts.x; i += lanesPerWorld) predictVertex(i);
    for (uint i = lane; i < pc.counts.y; i += lanesPerWorld) predictRigid(i);
    exchange();
}

void queryRun(uvec4 run, uvec4 trees) {
    uint body = run.x;
    bool plane = model.words[bodyBase(body)+7u].x == PLANE;
    if (run.y == 0 || run.y == body+1u) queryFaces(body,trees,plane);
    if (run.y == 0) queryRigids(body,trees,plane);
    else for (uint other = run.y; other < run.z && !overflow; ++other) rigidPair(body,other);
}

void scheduleContacts(uint lane, uvec4 trees) {
    countOnly = false;
    if (lane == 0) {
        generateAttachments();
        if (trees.y != 0 && !overflow) refitBounds(trees);
        manifoldSize = contactCount;
        candidateTotal = 0;
        failed = uint(overflow);
    }
    exchange();
    uvec2 runs = model.words[pc.search.x-1u].xy;
    for (uint tile = 0; tile < runs.y && failed == 0; tile += lanesPerWorld) {
        bool valid = lane < runs.y-tile;
        uvec4 run;
        if (valid) run = model.words[runs.x+tile+lane];
        // Count first, assign disjoint output ranges, then emit only nonempty runs.
        // Even a dense world needs no quadratic pair or witness staging allocation.
        for (uint pass = 0; pass < 2u; ++pass) {
            countOnly = pass == 0;
            contactCount = 0;
            candidateCount = 0;
            overflow = false;
            if (valid) queryRun(run,trees);
            if (countOnly) {
                starts[lane] = overflow ? NONE : contactCount;
                tested[lane] = candidateCount;
                exchange();
                if (lane == 0) {
                    for (uint j = 0; j < min(lanesPerWorld,runs.y-tile); ++j) {
                        uint size = starts[j];
                        starts[j] = manifoldSize;
                        candidateTotal += min(tested[j], NONE-candidateTotal);
                        if (size > pc.counts.w-manifoldSize) failed = 1;
                        manifoldSize += min(size,pc.counts.w-manifoldSize);
                    }
                }
                exchange();
                valid = valid && contactCount != 0 && failed == 0;
                contactBase = starts[lane];
            }
        }
        exchange();
    }
    contactBase = 0;
    if (failed != 0 && lane == 0) {
        // Recover the serial stopping point for the published overflow statistics.
        countOnly = false;
        generateContacts(trees);
        candidateTotal = candidateCount;
    }
    exchange();
    contactCount = manifoldSize;
    candidateCount = candidateTotal;
    overflow = failed != 0;
}

// Each movable body follows all its earlier rigid contact neighbors. Pack the
// active bodies by wave once per manifold, retaining the original order of
// dependent updates. Vertices have already been solved when the first wave runs.
uint rigidWaveBase() { return referencesBase + 4u*pc.counts.w; }
void planRigidWaves() {
    uint n = pc.counts.y, level = rigidWaveBase(), offsets = level+n, order = offsets+n+1u;
    rigidWaves = 0;
    for (uint body = 0; body < n; ++body) {
        uvec2 range = blockContacts(pc.counts.x+body);
        if (range.x == range.y) continue;
        uint wave = 0;
        for (uint j = range.x; j < range.y; ++j) {
            Contact c = contacts.values[contactBase+collisionScratch.words[referencesBase+j]];
            uvec4 other = rigidEndpoint(c.a) && c.a.x == body ? c.b : c.a;
            if (rigidEndpoint(other) && other.x < body && modelFloat(bodyBase(other.x)).w > 0)
                wave = max(wave,1u+collisionScratch.words[level+other.x]);
        }
        collisionScratch.words[level+body] = wave;
        if (wave == rigidWaves) {
            collisionScratch.words[offsets+wave] = 0;
            ++rigidWaves;
        }
        ++collisionScratch.words[offsets+wave];
    }
    uint total = 0;
    for (uint wave = 0; wave < rigidWaves; ++wave) {
        total += collisionScratch.words[offsets+wave];
        collisionScratch.words[offsets+wave] = total;
    }
    collisionScratch.words[offsets+rigidWaves] = total;
    for (uint body = n; body > 0;) {
        --body;
        uvec2 range = blockContacts(pc.counts.x+body);
        if (range.x != range.y) {
            uint wave = collisionScratch.words[level+body];
            uint slot = --collisionScratch.words[offsets+wave];
            collisionScratch.words[order+slot] = body;
        }
    }
}

void scheduleBlocks(uint lane) {
    if (lane == 0) {
        lastChangedSweep = 0;
        rigidWaves = 0;
        if (contactCount != 0) {
            indexContacts();
            planRigidWaves();
        }
    }
    exchange();
}

bool solveBlocks(uint lane) {
    bool changed = false;
    uint first = 0;
    for (uint wave = 0; first < pc.counts.x; ++wave) {
        uint end = model.words[2u*wave+1u].w;
        for (uint i = first+lane; i < end; i += lanesPerWorld)
            changed = solveVertex(model.words[2u*i+1u].z) || changed;
        exchange();
        first = end;
    }
    uint offsets = rigidWaveBase()+pc.counts.y, order = offsets+pc.counts.y+1u;
    for (uint wave = 0; wave < rigidWaves; ++wave) {
        uint end = collisionScratch.words[offsets+wave+1u];
        for (uint i = collisionScratch.words[offsets+wave]+lane; i < end; i += lanesPerWorld)
            changed = solveRigid(collisionScratch.words[order+i]) || changed;
        exchange();
    }
    return changed;
}

void scheduleFinish(uint lane) {
    if (lane == 0) measureContacts();
    for (uint i = lane; i < pc.counts.x; i += lanesPerWorld) finishVertex(i);
    for (uint i = lane; i < pc.counts.y; i += lanesPerWorld) finishRigid(i);
    exchange();
}
