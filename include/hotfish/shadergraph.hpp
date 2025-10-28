#ifndef INC_HOTFISH_SHADERGRAPH_HPP
#define INC_HOTFISH_SHADERGRAPH_HPP

#include <list>
#include <string>
//#include <hotfish/platform.hpp>
#include <hotfish/linalg.hpp>

namespace hotfish {

/**
 * \namespace shader
 * \brief Classes for constructing shader graphs
 * 
 * 
 */
namespace shader {

using hotfish::linalg::Vec3f;
using hotfish::linalg::Vec4f;

class ShaderGraph;

/// @brief Base class for shader nodes
class AbstractShaderNode {
protected:
    /// @brief Shader graph to which this node belongs
    ShaderGraph* graph;
    /// @brief Protected constructor
    AbstractShaderNode(ShaderGraph* graph): graph(graph) {}
public:
    virtual ~AbstractShaderNode() {}
    //static HOTFISH_PUBLIC AbstractShaderNode* context();
};

/// @brief Represents a parameter binding for an @ref Input
class ParameterBinding {
    std::string name;
public:
    /// @brief Construct with the parameter name
    ParameterBinding(std::string_view name) : name(name) {}

    /// @brief Get the parameter name
    const std::string& name() const noexcept { return name; }
};

/// @brief Wrapper for shader node input properties
/// @tparam Value value type
template <typename Value>
class Input {
    Value defaultValue;
    ParameterBinding defaultBinding;
public:
    /// @brief Define an input with a constant default value
    Input(const Value& defaultValue) : defaultValue(defaultValue) {}
    /// @brief Define an input with a default binding and no default value
    Input(std::string_view parameterName) : defaultBinding(parameterName) {}
    /// @brief Define an input with a default binding, and a fall-back default value
    Input(const Value& defaultValue, std::string_view parameterName) : 
        defaultValue(defaultValue), defaultBinding(parameterName) {}
};

/// @brief Wrapper for shader node output properties
/// @tparam Value value type
template <typename Value>
class Output {

};

/// @brief Implements shading based on bidirectional scattering distribution functions (BSDF)
class PhysicallyBasedMaterial {
public:
    /// @brief Material base color
    Input<Vec3f> baseColor = Vec3f({ 0.5f, 0.5f, 0.5f });
    /// @brief Material metallicity factor in range [0, 1]
    Input<float> metallic = 0.05f;
    /// @brief Material roughness in range [0, 1]
    Input<float> roughness = 0.5f;
    /// @brief Index of refraction
    Input<float> IOR = 1.5f;
    /// @brief Alpha channel for the computed color
    Input<float> alpha = 1.0f;
    /// @brief Surface normal
    Input<Vec3f> normal;
    /// @brief Output color
    Output<Vec4f> color;
};

/// @brief Terminal node representing output from the fragment shader
class FragmentOutput {
public:
    /// @brief Fragment color
    Input<Vec4f> color;
};

/// @brief A graph of shader notes representing a shader computation
class ShaderGraph {
    std::list<AbstractShaderNode*> nodes;

public:
    ~ShaderGraph() {
        for (auto n : nodes)
            delete n;
    }

    /// @brief Add a new node to the graph
    /// @tparam Node node type
    /// @tparam ...Args constructor argument types
    /// @param ...args constructor arguments for the node
    /// @return The newly-created node
    template <typename Node, typename... Args>
    Node* add(Args&&... args) {
        Node* n = new Node(this, std::forward(args), ...);
        nodes.push_back(n);
        return n;
    }
};

}

}

#endif // INC_HOTFISH_SHADERGRAPH_HPP
