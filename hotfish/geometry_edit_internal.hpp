// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hotfish/geometry.hpp>

namespace hotfish::geom::detail {

struct FaceGeometryError : std::invalid_argument {
    SolidIssueCode code;
    int face;

    FaceGeometryError(SolidIssueCode code, int face, const char* message)
        : std::invalid_argument(message), code(code), face(face) {}
};

// Append the same two corner triangles for rendering and solid geometry.
bool triangulateQuad(const PolygonMesh& mesh, int face, TriangulationMap& result);

// Solid geometry must retain every boundary corner, even on collinear edges.
TriangulationMap triangulateSolidSurface(const PolygonMesh& mesh);

struct TopologyAnalysis {
    std::vector<std::vector<int>> components;
    std::vector<bool> flip;
    SolidValidation validation;
};

TopologyAnalysis analyzeTopology(const TriangleMesh& mesh);
TopologyAnalysis analyzeTopology(const PolygonMesh& mesh);
TopologyAnalysis analyzeSolid(const TriangleMesh& mesh);
TopologyAnalysis analyzeSolid(const PolygonMesh& mesh);

} // namespace hotfish::geom::detail
