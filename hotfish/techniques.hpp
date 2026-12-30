// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>

namespace hotfish::scene {

/// PBR for a single UV stream, indexed glTF UV streams, or a mesh without UVs.
struct GltfSurface {
    shader::FragmentColor::Coverage coverage;
    bool doubleSided;
    bool normalMap;
};
Technique* makePbr(Scene* scene, const shader::VertexParameters& vertexParams, const GltfSurface* gltf = nullptr);
const Technique& resolveTechnique(const Technique* technique);

}  // namespace hotfish::scene
