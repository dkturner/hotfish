// Cooperative path for a single rigid world with at most 32 bodies and 64 joints.
const uint lanesPerWorld = 32u;
shared vec3 jointForce[64], parentTorque[64], childTorque[64];
shared uint produced[32], candidates[32], groupOf[32], groups;
shared uint manifoldSize, failed, lastChangedSweep;

void exchange() {
    groupMemoryBarrier();
    barrier();
}

void schedulePredict(uint lane) {
    for (uint j = lane; j < pc.joints.y; j += 32u) {
        JointPose joint;
        vec3 force, torque;
        jointWrench(j,joint,force,torque);
        jointForce[j] = force;
        parentTorque[j] = torque + cross(jointArm(joint.ids.x,joint.point),force);
        childTorque[j] = -torque + cross(jointArm(joint.ids.y,joint.point),-force);
    }
    barrier();
    if (lane < pc.counts.y) {
        vec3 force = vec3(0), torque = vec3(0);
        for (uint j = 0; j < pc.joints.y; ++j) {
            uvec2 ends = model.words[pc.joints.x+9u*j].xy;
            if (ends.x == lane) { force += jointForce[j]; torque += parentTorque[j]; }
            if (ends.y == lane) { force -= jointForce[j]; torque += childTorque[j]; }
        }
        uint s = bodyState(lane);
        state.values[s+2u] = vec4(force,0);
        state.values[s+3u] = vec4(torque,0);
        predictRigid(lane);
    }
    exchange();
}

// First emit independent per-body contact runs. Compact them once in body
// order, retaining the existing BVH traversal and witness order within each run.
void scheduleContacts(uint lane, uvec4 trees) {
    if (lane == 0) {
        failed = 0;
        if (trees.y != 0) refitBounds(trees);
    }
    exchange();
    uint n = pc.counts.y;
    contactBase = pc.counts.w + 4u*lane*(2u*n-lane-1u);
    contactCount = 0;
    candidateCount = 0;
    overflow = false;
    if (lane < n) queryRigids(lane,trees,model.words[bodyBase(lane)+7u].x == PLANE);
    produced[lane] = contactCount;
    candidates[lane] = candidateCount;
    if (overflow) atomicOr(failed,1u);
    barrier();
    uint start = 0;
    for (uint i = 0; i < lane; ++i) start += produced[i];
    if (lane == 0) {
        uint total = 0, tested = 0;
        for (uint i = 0; i < n; ++i) { total += produced[i]; tested += candidates[i]; }
        manifoldSize = min(total,pc.counts.w);
        candidateCount = tested;
        if (total > pc.counts.w) atomicOr(failed,1u);
    }
    barrier();
    overflow = failed != 0;
    if (!overflow) {
        for (uint i = 0; i < contactCount; ++i)
            contacts.values[start+i] = contacts.values[contactBase+i];
    }
    contactBase = 0;
    contactCount = manifoldSize;
    exchange();
}

// Orient each dynamic contact from the earlier body to the later body.
// Independent bodies share a wave, preserving every Gauss-Seidel dependency.
void scheduleRigidBodies() {
    groups = 1;
    lastChangedSweep = 0;
    indexContacts();
    for (uint body = 0; body < pc.counts.y; ++body) {
        uint wave = 0;
        uvec2 range = blockContacts(body);
        for (uint i = range.x; i < range.y; ++i) {
            Contact c = contacts.values[collisionScratch.words[referencesBase+i]];
            uint other = c.a.x == body ? c.b.x : c.a.x;
            if (other < body && modelFloat(bodyBase(other)).w > 0) wave = max(wave,1u+groupOf[other]);
        }
        groupOf[body] = wave;
        groups = max(groups,wave+1u);
    }
}

void gatherContactForce(uint body) {
    uint base = forceIndex(body);
    vec3 total = vec3(contactForces.values[base],contactForces.values[base+1],contactForces.values[base+2]);
    for (uint i = 0; i < contactCount; ++i) {
        Contact c = contacts.values[i];
        if (c.a.x != body && c.b.x != body) continue;
        vec3 force = reportedForce(c);
        if (c.a.x == body) total += force;
        if (c.b.x == body) total -= force;
    }
    contactForces.values[base] = total.x;
    contactForces.values[base+1] = total.y;
    contactForces.values[base+2] = total.z;
}

void scheduleBlocks(uint lane) {
    if (lane == 0) scheduleRigidBodies();
    exchange();
}

bool scheduleIteration(uint lane, uint iteration) {
    bool changed = false;
    for (uint wave = 0; wave < groups; ++wave) {
        if (lane < pc.counts.y && groupOf[lane] == wave) changed = solveRigid(lane);
        exchange();
    }
    for (uint i = lane; i < contactCount; i += lanesPerWorld) changed = updateMultiplier(i) || changed;
    // Tag this sweep so all lanes decide together, without resetting a flag each iteration.
    if (changed) atomicExchange(lastChangedSweep,iteration+1u);
    exchange();
    return lastChangedSweep == iteration+1u;
}

void scheduleFinish(uint lane) {
    if (lane < pc.counts.y) {
        gatherContactForce(lane);
        finishRigid(lane);
    }
    exchange();
}
