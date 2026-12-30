// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
// Execution schedule for generated tensor elements. Only indexed loads,
// ordered updates, group reduction and rigid world storage live here.

// Contact transfer and projection use one group per environment. The elastic
// tangent uses a group per control and the PCG reduction one per environment.
#ifdef ELASTIC
// Each nonempty span contributes sixteen quadrature points.
layout(local_size_x=16) in;
#else
layout(local_size_x=64) in;
#endif
layout(std430,binding=0) coherent buffer Positions { float pos[]; };
layout(std430,binding=1) buffer Poses { float poses[]; };
layout(std430,binding=2) coherent buffer State { vec4 state[]; };
layout(std430,binding=3) readonly buffer Model { vec4 model[]; };
layout(std430,binding=4) readonly buffer Tables { uvec4 data[]; };
layout(std430,binding=5) buffer Targets { float targets[]; };
layout(std430,binding=6) buffer Weights { float weights[]; };
layout(std430,binding=7) coherent buffer Multipliers { vec4 multipliers[]; };
layout(std430,binding=8) readonly buffer Status { uint status[]; };
layout(std430,binding=9) readonly buffer Source { float src[]; };
layout(std430,binding=10) readonly buffer Field { vec4 coefficients[]; };
layout(push_constant) uniform Params {
    uint total, bodies, stride, iterations, mode;
    float h;
    uint rigidBase, backup;
};
uint env, base, count;
vec3 point(uint i) {
    uint k=3*(env*count+i);
    return vec3(pos[k],pos[k+1],pos[k+2]);
}
void put(uint i, vec3 p) {
    uint k=3*(env*count+i);
    pos[k]=p.x; pos[k+1]=p.y; pos[k+2]=p.z;
}
vec3 previous(uint i) { return state[base+3*i].xyz; }
void syncGroup() { groupMemoryBarrier(); barrier(); }

#ifndef ELASTIC
void interpolate(uint r) {
    uvec2 row=data[data[0].y+r].xy;
    vec3 p=vec3(0), v=p;
    for (uint j=0; j<row.y; ++j) {
        uvec2 w=data[row.x+j].xy;
        vec3 dp,dv;
        // @interpolate
        p+=dp;
        v+=dv;
    }
    state[base+stride-data[0].z+r]=vec4(p,0);
    state[base+3*(count+r)+2]=vec4(v,0);
}

// Mass-weighted transpose of interpolation. Preserve the velocity impulses
// from continuous collision response separately from position corrections.
void predict(uint i) {
    uint s=base+3*i;
    vec3 x=point(i);
    vec3 residual=state[s+2].xyz-(x-previous(i))/h;
    uvec4 c=data[data[0].w+i];
    for (uint j=0; j<c.w; ++j) {
        uvec2 w=data[c.z+j].xy;
        uint p=base+3*w.x;
        vec3 dp,dv;
        // @contact
        x+=dp;
        residual+=dv;
    }
    put(i,x);
    state[s+1]=vec4(x,1);
    state[s+2].xyz=residual;
}

#else
// Local element block for Green strain and change of second fundamental
// form in the rest warp/weft frame. The bending derivative includes d(normal).
shared vec3 gradient[gl_WorkGroupSize.x];
shared mat3 hessian[gl_WorkGroupSize.x];
// The constraint multipliers are reset after elasticity. Reuse their space
// for r, p, Ap, accumulated displacement and the six diagonal block entries.
uint scratch(uint i) { return 6u*(env*count+i); }
vec3 precondition(uint s, vec3 rhs) {
    vec4 a=multipliers[s+4];
    vec2 b=multipliers[s+5].xy;
    float scale=max(1e-20,max(a.x,max(a.w,b.y)));
    mat3 block=mat3(a.x,a.y,a.z,a.y,a.w,b.x,a.z,b.x,b.y)/scale;
    rhs/=scale;
    vec3 change;
    // @solve
    return change;
}
void assemble(uint i, uint lane) {
    uint s=scratch(i);
    if (model[2*i].w==0 || state[base+3*i+1].w==0 || data[data[0].w+i].y==0) {
        if (lane==0 && mode==5) {
            for (uint j=0;j<6;++j) multipliers[s+j]=vec4(0);
            multipliers[s+4]=vec4(1,0,0,1);
            multipliers[s+5].y=1;
        }
        return;
    }
    float im=1.0;
    float mass=1.0/model[2*i].w;
    vec3 g=vec3(0);
    mat3 H=mat3(0);
    uvec2 refs=data[data[0].w+i].xy;
    for (uint j=lane; j<refs.y; j+=gl_WorkGroupSize.x) {
        uvec2 link=data[refs.x+j].xy;
        uint q=link.x;
        vec4 ref=uintBitsToFloat(data[q]);
        uvec3 record=data[q+1].xyz;
        vec4 k=coefficients[record.x];
        vec4 material=coefficients[record.x+1], extra=coefficients[record.x+2];
        vec3 U=vec3(0), V=U, A=U, B=U, C=U;
        vec3 oldU=U, oldV=U, oldA=U, oldB=U, oldC=U;
        vec3 pU=U, pV=U, pA=U, pB=U, pC=U;
        for (uint l=0; l<SUPPORT_WIDTH; ++l) {
            uint b=q+2+2*l;
            vec3 w=uintBitsToFloat(data[b].yzw);
            vec2 t=uintBitsToFloat(data[b+1].xy);
            uint id=data[b].x;
            vec3 p=point(id), o=previous(id);
            U+=w.x*p; V+=w.y*p; A+=w.z*p; B+=t.x*p; C+=t.y*p;
            oldU+=w.x*o; oldV+=w.y*o; oldA+=w.z*o; oldB+=t.x*o; oldC+=t.y*o;
            if (mode==6) {
                vec3 d=multipliers[scratch(id)+1].xyz;
                pU+=w.x*d; pV+=w.y*d; pA+=w.z*d; pB+=t.x*d; pC+=t.y*d;
            }
        }
        vec3 w=uintBitsToFloat(data[link.y].yzw);
        vec2 secondWeights=uintBitsToFloat(data[link.y+1].xy);
        // @element
    }
    gradient[lane]=g;
    hessian[lane]=H;
    barrier();
    for (uint n=gl_WorkGroupSize.x/2; n>0; n/=2) {
        if (lane<n) {
            gradient[lane]+=gradient[lane+n];
            hessian[lane]+=hessian[lane+n];
        }
        barrier();
    }
    if (lane==0) {
        if (mode==6) {
            multipliers[s+2]=vec4(gradient[0]+mass*multipliers[s+1].xyz,0);
            return;
        }
        mat3 D=hessian[0]+mat3(mass);
        multipliers[s+4]=vec4(D[0],D[1].y);
        multipliers[s+5]=vec4(D[1].z,D[2].z,0,0);
        vec3 r=mass*(state[base+3*i+1].xyz-point(i))-gradient[0];
        vec3 z=precondition(s,r);
        multipliers[s]=vec4(r,dot(r,z));
        multipliers[s+1]=vec4(z,0);
        multipliers[s+3]=vec4(0);
    }
}

vec3 reduceSum(uint lane,vec3 value) {
    barrier();
    gradient[lane]=value;
    barrier();
    for (uint n=gl_WorkGroupSize.x/2;n>0;n/=2) {
        if (lane<n) gradient[lane]+=gradient[lane+n];
        barrier();
    }
    return gradient[0];
}

// One independent PCG history per environment. Mode 8 commits the last
// iterate. A non-positive curvature truncates the solve for exact tangents.
void advance(uint lane) {
    vec3 sums=vec3(0);
    for (uint i=lane;i<count;i+=gl_WorkGroupSize.x) {
        uint s=scratch(i);
        sums.xy+=vec2(multipliers[s].w,dot(multipliers[s+1].xyz,multipliers[s+2].xyz));
    }
    sums=reduceSum(lane,sums);
    float rho=sums.x;
    bool positive=sums.y>1e-25;
    float alpha=positive ? rho/sums.y : 0;
    float next=0;
    for (uint i=lane;i<count;i+=gl_WorkGroupSize.x) {
        uint s=scratch(i);
        vec3 p=multipliers[s+1].xyz;
        vec4 delta=multipliers[s+3];
        delta.xyz+=(positive ? alpha : 1-delta.w)*p;
        if (mode==8) {
            put(i,point(i)+delta.xyz);
        } else {
            multipliers[s+3]=vec4(delta.xyz,1);
            vec3 r=positive ? multipliers[s].xyz-alpha*multipliers[s+2].xyz : vec3(0);
            vec3 z=precondition(s,r);
            float rz=dot(r,z);
            next+=rz;
            multipliers[s]=vec4(r,rz);
            multipliers[s+2]=vec4(z,0);
        }
    }
    if (mode==8) return;
    float beta=reduceSum(lane,vec3(next,0,0)).x/max(rho,1e-25);
    for (uint i=lane;i<count;i+=gl_WorkGroupSize.x) {
        uint s=scratch(i);
        multipliers[s+1].xyz=multipliers[s+2].xyz+beta*multipliers[s+1].xyz;
    }
}

void main() {
    if (backup!=0 && (status[0]!=0 || status[1]!=0)) return;
    env=gl_WorkGroupID.x;
    base=env*stride;
    count=data[0].x;
    uint j=gl_WorkGroupID.y+gl_NumWorkGroups.y*gl_WorkGroupID.z;
    if (mode>=7) advance(gl_LocalInvocationIndex);
    else if (j<count) assemble(j,gl_LocalInvocationIndex);
}
#endif

#ifndef ELASTIC
float mobilityOf(uint i) { return model[2*i].w*state[base+3*i+1].w; }

// Fold rows constrain the signed dihedral about the first boundary tangent.
void foldRow(uvec4 row, float angle, float compliance, inout float lambda) {
    mat3 D=mat3(0);
    for (uint j=0; j<row.y; ++j) {
        uvec4 b=data[row.x+j];
        D+=outerProduct(point(b.x),uintBitsToFloat(b.yzw));
    }
    mat3 J;
    float error,valid;
    // @dihedral
    if (valid==0) return;
    float denom=compliance;
    for (uint j=0; j<row.y; ++j) {
        uvec4 w=data[row.x+j];
        vec3 d=J*uintBitsToFloat(w.yzw);
        denom+=mobilityOf(w.x)*dot(d,d);
    }
    if (denom==0) return;
    float step;
    // @fold
    lambda+=step;
    for (uint j=0; j<row.y; ++j) {
        uvec4 w=data[row.x+j];
        put(w.x,point(w.x)+mobilityOf(w.x)*step*(J*uintBitsToFloat(w.yzw)));
    }
}

void constrain(uint i, uint iteration) {
    float w=weights[i];
    if (w<=0) return;
    uint k=data[1].z+2*i, slot=env*data[1].w+i;
    uvec4 row=data[k];
    vec3 params=uintBitsToFloat(data[k+1].xyz);
    float alpha,gamma;
    // @parameters
    vec3 lambda=iteration==0 ? vec3(0) : multipliers[slot].xyz;
    if (HAS_FOLDS && row.w!=0) {
        foldRow(row,params.z,alpha,lambda.x);
        multipliers[slot]=vec4(lambda,0);
        return;
    }
    vec3 target=vec3(targets[3*i],targets[3*i+1],targets[3*i+2]);
    vec3 delta=vec3(0), arm=delta, center=delta, offset=delta;
    float mobility=0, massInv=0;
    vec4 q=vec4(0,0,0,1);
    mat3 invI=mat3(0);
    uint p=7*(env*bodies+row.z), r=base+3*total+6*row.z;
    if (HAS_RIGID && row.z!=0xffffffffu) {
        uint rb=rigidBase+9*row.z;
        massInv=model[rb].w;
        mobility=massInv;
        q=vec4(poses[p+3],poses[p+4],poses[p+5],poses[p+6]);
        offset=model[rb+3].xyz;
        center=vec3(poses[p],poses[p+1],poses[p+2])+rotate(q,offset);
        arm=rotate(q,target-offset);
        target=center+arm;
        delta=state[r].xyz+rotate(state[r+1],rotate(conjugate(q),arm))-target;
        vec3 d=model[rb+2].xyz, o=model[rb+8].xyz;
        mat3 R=mat3(rotate(q,vec3(1,0,0)),rotate(q,vec3(0,1,0)),rotate(q,vec3(0,0,1)));
        invI=R*mat3(d.x,o.x,o.y,o.x,d.y,o.z,o.y,o.z,d.z)*transpose(R);
    }
    vec3 error=-target;
    for (uint j=0; j<row.y; ++j) {
        uvec2 b=data[row.x+j].xy;
        float a=uintBitsToFloat(b.y);
        vec3 x=point(b.x);
        error+=a*x;
        delta+=a*(x-previous(b.x));
        mobility+=a*a*mobilityOf(b.x);
    }
    if (mobility==0) return;
    vec3 impulse;
    if (!HAS_RIGID || row.z==0xffffffffu) {
        // @point
    } else {
        mat3 S=mat3(0,arm.z,-arm.y,-arm.z,0,arm.x,arm.y,-arm.x,0);
        mat3 rotational=S*invI*transpose(S);
        // @rigid
    }
    multipliers[slot]=vec4(lambda+impulse,0);
    for (uint j=0; j<row.y; ++j) {
        uvec2 b=data[row.x+j].xy;
        put(b.x,point(b.x)+mobilityOf(b.x)*uintBitsToFloat(b.y)*impulse);
    }
    if (HAS_RIGID && massInv>0) {
        vec3 angle=-invI*cross(arm,impulse);
        q=normalize(product(vec4(.5*angle,1),q));
        vec3 origin=center-massInv*impulse-rotate(q,offset);
        for (uint j=0; j<3; ++j) poses[p+j]=origin[j];
        for (uint j=0; j<4; ++j) poses[p+3+j]=q[j];
        state[r+4].xyz-=massInv*impulse/h;
        state[r+5].xyz+=angle/h;
    }
}

void main() {
    uint lane=gl_LocalInvocationIndex;
    if (mode==2 || mode==3) {
        uint j=gl_GlobalInvocationID.x;
        if (j<bodies && !isnan(src[j]) && !isinf(src[j])) {
            if (mode==2) weights[total+j]=clamp(src[j],0,1);
            else targets[total+j]=src[j];
        }
        return;
    }
    if (backup!=0 && (status[0]!=0 || status[1]!=0)) return;
    env=gl_WorkGroupID.x;
    base=env*stride;
    count=data[0].x;
    if (mode==0) {
        for (uint i=lane; i<data[0].z; i+=64) interpolate(i);
        return;
    }
    if (mode==1) {
        for (uint i=lane; i<count; i+=64) predict(i);
        syncGroup();
        // Enforce Dirichlet controls throughout the solve, including at seams.
        if (lane==0) for (uint i=0; i<data[1].w; ++i) {
            uvec4 row=data[data[1].z+2*i];
            if (weights[i]!=1 || row.y!=1 || row.z!=0xffffffffu || row.w!=0) continue;
            uint id=data[row.x].x;
            if (model[2*id].w==0 || uintBitsToFloat(data[row.x].y)!=1) continue;
            state[base+3*id+1].w=0;
            put(id,vec3(targets[3*i],targets[3*i+1],targets[3*i+2]));
        }
        return;
    }
    // Project attachments after the implicit elastic update. Rows may share
    // controls, so use deterministic Gauss-Seidel order within an environment.
    if (lane==0) {
        for (uint it=0; it<iterations; ++it)
            for (uint i=0; i<data[1].w; ++i) constrain(i,it);
    }
    syncGroup();
    for (uint i=lane; i<count; i+=64)
        state[base+3*i+2].xyz+=(point(i)-previous(i))/h;
}
#endif
