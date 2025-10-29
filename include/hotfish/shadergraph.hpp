#ifndef INC_HOTFISH_SHADERGRAPH_HPP
#define INC_HOTFISH_SHADERGRAPH_HPP

#include <list>
#include <string>
#include <vector>
#include <hotfish/platform.hpp>
#include <hotfish/linalg.hpp>

namespace hotfish {

/**
 * \namespace shader
 * \brief Classes for constructing shader graphs
 * 
 * 
 */
namespace shader {

/// @brief Maps a C++ type to a GLSL type: can be specialized for custom types
template <typename T> inline std::string_view glType() {
    static_assert(false, "glType not defined for this type");
    return nullptr;
}

using hotfish::linalg::Mat4f;
using hotfish::linalg::Vec2i;
using hotfish::linalg::Vec3i;
using hotfish::linalg::Vec3f;
using hotfish::linalg::Vec4f;

template<> inline std::string_view glType<Mat4f>() { return "mat4"; }
template<> inline std::string_view glType<Vec2i>() { return "ivec2"; }
template<> inline std::string_view glType<Vec3i>() { return "ivec3"; }
template<> inline std::string_view glType<Vec3f>() { return "vec3"; }
template<> inline std::string_view glType<Vec4f>() { return "vec4"; }
template<> inline std::string_view glType<float>() { return "float"; }
template<> inline std::string_view glType<int32_t>() { return "int"; }
template<> inline std::string_view glType<uint32_t>() { return "uint"; }
template<> inline std::string_view glType<bool>() { return "bool"; }

class ShaderGraph;
class AbstractShaderNode;

/// @brief Represents a parameter binding for an @ref Input
class ParameterBinding {
    std::string nm;

   public:
    ParameterBinding() = default;
    /// @brief Construct with the parameter name
    ParameterBinding(std::string_view name) : nm(name) {}

    /// @brief Get the parameter name
    const std::string& name() const noexcept { return nm; }

    /// @brief `true` if this is a valid binding
    bool valid() const noexcept { return nm.size() > 0; }
};

inline ParameterBinding binding(std::string_view name) {
    return ParameterBinding(name);
}

namespace {

struct Missing {};

template <typename T>
inline constexpr bool is_missing(const T&) {
    return false;
}

inline constexpr bool is_missing(const Missing&) {
    return true;
}

}  // namespace

class AbstractOutput;

/// @brief Base class for inputs to allow type-independent handling
class AbstractInput {
public:
    /// @brief Gets the type of the input
    virtual std::string_view glType() const = 0;
    /// @brief Gets the node to which this input belongs
    virtual AbstractShaderNode* node() = 0;
    /// @brief Gets the output which is connected to this input
    /// @return A pointer to the output, or `nullptr`
    virtual AbstractOutput* source() = 0;
    /// @brief Gets the parameter binding for this input
    /// @return A pointer to the binding, or `nullptr`
    virtual const ParameterBinding* binding() const = 0;
};

/// @brief Base class for outputs to allow type-independent handling
class AbstractOutput {
public:
    /// @brief Gets the type of the output
    virtual std::string_view glType() const = 0;
    /// @brief Gets the node to which this output belongs
    virtual AbstractShaderNode* node() = 0;
    /// @brief Gets a vector of the input pins to which this output is connected
    virtual std::vector<AbstractInput*> targets() = 0;
};

/// @brief Base class for shader nodes
class AbstractShaderNode {
    template <typename Value> friend class Input;
    template <typename Value> friend class Output;

    void addInput(AbstractInput* input) { ins.push_back(input); }
    void addOutput(AbstractOutput* output) { outs.push_back(output); }
    static HOTFISH_PUBLIC AbstractShaderNode* context();

protected:
    /// @brief Shader graph to which this node belongs
    ShaderGraph* graph;
    /// @brief List of inputs
    std::vector<AbstractInput*> ins;
    /// @brief Lits of outputs
    std::vector<AbstractOutput*> outs;
    /// @brief Protected constructor
    HOTFISH_PUBLIC AbstractShaderNode(ShaderGraph* graph);

public:
    virtual ~AbstractShaderNode() {}
    /// @brief The node's input pins
    const std::vector<AbstractInput*>& inputs() const { return ins; }
    /// @brief The node's output pins
    const std::vector<AbstractOutput*>& outputs() const { return outs; }
};

/// @brief Wrapper for shader node output properties
/// @tparam Value value type
template <typename Value>
class Output : public AbstractOutput {
    AbstractShaderNode* n;

   public:
    Output() {
        n = AbstractShaderNode::context();
        n->addOutput(this);
    }
    /// @brief Gets the type of the output
    std::string_view glType() const override { return shader::glType<Value>(); }
    /// @brief Gets the node to which this output belongs
    AbstractShaderNode* node() override { return n; }
    std::vector<AbstractInput*> targets() override;
};

/// @brief Wrapper for shader node input properties
/// @tparam Value value type
template <typename Value>
class Input : public AbstractInput {
    AbstractShaderNode* n;
    Value value;
    ParameterBinding bind;
public:
    /// @brief Define an input with a constant default value
    Input(const Value& defaultValue) : value(defaultValue) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding and no default value
    Input(ParameterBinding defaultBinding) : bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding, and a fall-back default value
    Input(const Value& defaultValue, ParameterBinding defaultBinding)
        : value(defaultValue), bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Gets the type of the input
    std::string_view glType() const override { return shader::glType<Value>(); }
    /// @brief Gets the node to which this input belongs
    AbstractShaderNode* node() override { return n; }
    /// @brief Gets the binding for this input
    const ParameterBinding* binding() const override { if (bind.valid()) return &bind; return nullptr; }
    /// @brief Link this input to another node's output
    inline Output<Value>& operator = (Output<Value>& linkage);
    /// @brief Set this input's default value
    inline Value& operator = (const Value& value) { return this->value = value; }
    /// @brief Bind this input to a shader parameter or input
    inline ParameterBinding& operator = (const ParameterBinding& binding) { return this->bind = binding; }
    AbstractOutput* source() override;
};

/// @brief Implements shading based on bidirectional scattering distribution functions (BSDF)
class PhysicallyBasedMaterial : public AbstractShaderNode {
    friend class ShaderGraph;
    PhysicallyBasedMaterial(ShaderGraph* graph) : AbstractShaderNode(graph) {}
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
    Input<Vec3f> normal = binding("normal");
    /// @brief Output color
    Output<Vec4f> color;
};

/// @brief Intermediate class for tagging vertex shader outputs
class VertexOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    VertexOutput(ShaderGraph* graph) : AbstractShaderNode(graph) {}
};

/// @brief Terminal node representing the vertex position output from the vertex shader
class VertexPosition : public VertexOutput {
    friend class ShaderGraph;
    VertexPosition(ShaderGraph* graph) : VertexOutput(graph) {}
public:
    /// @brief Vertex position
    Input<Vec4f> position = Vec4f(0, 0, 0, 0);
};

/// @brief Intermediate class for tagging fragment shader outputs
class FragmentOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    FragmentOutput(ShaderGraph* graph) : AbstractShaderNode(graph) {}
};

/// @brief Terminal node representing color output from the fragment shader
class FragmentColor : public FragmentOutput {
    friend class ShaderGraph;
    FragmentColor(ShaderGraph* graph) : FragmentOutput(graph) {}
public:
    /// @brief Fragment color
    Input<Vec4f> color = Vec4f(0.5f, 0.5f, 0.5f, 1.0f);
};

/// @brief A link from one node's output to another node's input
struct NodeLink {
    /// @brief The source (output value)
    AbstractOutput* source;
    /// @brief The target (input value)
    AbstractInput* target;
};

/// @brief A vertex attribute declaration (type and name)
struct VertexAttributeDecl {
    /// @brief GLSL type
    std::string glType;
    /// @brief Attribute name
    std::string name;
};

/// @brief A list of vertex attributes
class VertexAttributes : std::list<VertexAttributeDecl> {
public:
    /// @brief Add a new attribute to the list
    template <typename T> void add(std::string_view name) {
        push_back({ glType<T>(), name });
    }
};

class ShaderDef;

/// @brief A graph of shader notes representing a shader computation
class ShaderGraph {
    std::list<AbstractShaderNode*> m_nodes;
    std::list<NodeLink> m_links;

public:
    ~ShaderGraph() {
        for (auto n : m_nodes)
            delete n;
    }

    /// @brief Add a new node to the graph
    /// @tparam Node node type
    /// @tparam ...Args constructor argument types
    /// @param ...args constructor arguments for the node
    /// @return The newly-created node
    template <typename Node, typename... Args>
    Node* add(Args&&... args) {
        Node* n = new Node(this, std::forward(args)...);
        m_nodes.push_back(n);
        return n;
    }

    /// @brief Creates a link from an output to an input
    inline void link(AbstractOutput* from, AbstractInput* to) {
        for (auto it = m_links.begin(); it != m_links.end(); ++ it) {
            if (it->target == to) {
                it->source = from;
                return;
            }
        }
        m_links.emplace_back(NodeLink { from, to });
    }

    /// @brief List of nodes in the graph
    const std::list<AbstractShaderNode*>& nodes() const { return m_nodes; }
    /// @brief List of links between nodes
    const std::list<NodeLink>& links() const { return m_links; }

    /// @brief Compile this graph to a shader definition
    HOTFISH_PUBLIC ShaderDef compile(const std::list<VertexAttributeDecl>& vertexAttributes) const;

    /// @brief Render a fragment
    /// @param color Color to render
    inline Output<Vec4f>& frag(Output<Vec4f>& color) {
        auto node = add<FragmentColor>();
        return node->color = color;
    }

    /// @brief Physically-based rendering
    /// @param bc Base color
    /// @param m Metallicity
    /// @param r Roughness
    /// @param ior Index of refraction
    /// @param a Alpha channel
    /// @param n Surface normal
    /// @return An rgba color
    template <typename BC = Missing, typename M = Missing, typename R = Missing,
              typename IOR = Missing, typename A = Missing, typename N = Missing>
    inline Output<Vec4f>& pbr(BC bc = BC(), M m = M(), R r = R(), IOR ior = IOR(), A a = A(), N n = N()) {
        auto node = add<PhysicallyBasedMaterial>();
        if constexpr (!is_missing(bc)) node->baseColor = bc;
        if constexpr (!is_missing(m)) node->metallic = m;
        if constexpr (!is_missing(r)) node->roughness = r;
        if constexpr (!is_missing(ior)) node->IOR = ior;
        if constexpr (!is_missing(a)) node->alpha = a;
        if constexpr (!is_missing(n)) node->normal = n;
        return node->color;
    }
};

/// @brief A shader definition (compiled multi-stage shader with metadata)
class ShaderDef {
public:
    /// @brief Get the SPIR-V intermediate code
    HOTFISH_PUBLIC std::vector<uint32_t> spirv() const noexcept;
};

inline std::vector<uint32_t> toSpirv(const ShaderDef& def) {
    return def.spirv();
}

template <typename Value>
inline Output<Value>& Input<Value>::operator=(Output<Value>& linkage) {
    n->graph->link(&linkage, this);
    return linkage;
}

template <typename Value>
AbstractOutput* Input<Value>::source() {
    for (auto& l : n->graph->links())
        if (l.target == this) return l.source;
    return nullptr;
}

template <typename Value>
std::vector<AbstractInput*> Output<Value>::targets() {
    std::vector<AbstractInput*> ins;
    for (auto& l : n->graph->links())
        if (l.source == this) ins.push_back(l.target);
    return ins;
}

} // namespace shader

} // namespace hotfish

#endif // INC_HOTFISH_SHADERGRAPH_HPP
