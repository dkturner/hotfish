// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Aggregate include for shader graph interfaces and node types.

#ifndef INC_HOTFISH_SHADERGRAPH_HPP
#define INC_HOTFISH_SHADERGRAPH_HPP

namespace hotfish {

/**
 * \namespace hotfish::shader
 * \brief Classes for constructing shader graphs
 * 
 * The central class in this namespace is @ref hotfish::shader::ShaderGraph. This acts
 * both as a container for shader nodes, and as a factory, providing convenience methods
 * such as @ref hotfish::shader::ShaderGraph::pbr.
 * 
 * See [Give a mesh a parameterized shader](materials.md) for a complete material.
 * \see hotfish::shader::ShaderGraph for more details
 */
namespace shader { }

} // namespace hotfish

#include <hotfish/shaders/graph.hpp>
#include <hotfish/shaders/fragment.hpp>

#endif // INC_HOTFISH_SHADERGRAPH_HPP
