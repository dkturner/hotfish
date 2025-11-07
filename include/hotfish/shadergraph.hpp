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

/// @brief A type declaration in GLSL
struct GLSLType {
    /// @brief GLSL base type, e.g. "vec3"
    std::string baseType;
    /// @brief Array dimensions, e.g. `float x[3][2]` would have dimensions {3, 2}
    std::vector<int> arrayDims;

    /// @brief Equality comparison
    inline bool operator ==(const GLSLType& other) const {
        if (baseType != other.baseType) return false;
        if (arrayDims.size() != other.arrayDims.size()) return false;
        for (int i = 0; i < arrayDims.size(); ++ i)
            if (arrayDims[i] != other.arrayDims[i])
                return false;
        return true;
    }
};

namespace {
    template <typename T> struct ShouldNotHappen : std::false_type {};
}

/// @brief Maps a C++ type to a GLSL type: can be specialized for custom types
template <typename T> inline GLSLType glType() {
    static_assert(ShouldNotHappen<T>::value, "glType not defined for this type");
    return {};
}

using hotfish::linalg::Mat4f;
using hotfish::linalg::Vec2i;
using hotfish::linalg::Vec3i;
using hotfish::linalg::Vec2f;
using hotfish::linalg::Vec3f;
using hotfish::linalg::Vec4f;

/// @brief Tagging type for image URIs
class ImageUri : public std::string {};

template<> inline GLSLType glType<Mat4f>() { return { "mat4", {}}; }
template<> inline GLSLType glType<Vec2i>() { return { "ivec2", {}}; }
template<> inline GLSLType glType<Vec3i>() { return { "ivec3", {}}; }
template<> inline GLSLType glType<Vec2f>() { return { "vec2", {}}; }
template<> inline GLSLType glType<Vec3f>() { return { "vec3", {}}; }
template<> inline GLSLType glType<Vec4f>() { return { "vec4", {}}; }
template<> inline GLSLType glType<float>() { return { "float", {}}; }
template<> inline GLSLType glType<int32_t>() { return { "int", {}}; }
template<> inline GLSLType glType<uint32_t>() { return { "uint", {}}; }
template<> inline GLSLType glType<bool>() { return { "bool", {}}; }
template<> inline GLSLType glType<ImageUri>() { return { "int", {}}; }

class ShaderGraph;
class AbstractShaderNode;
class AbstractShaderNodeVisitor;

/// @brief Represents a binding for an @ref Input
class InputBinding {
    std::string nm;

   public:
    InputBinding() = default;
    /// @brief Construct with the parameter name
    InputBinding(std::string_view name) : nm(name) {}

    /// @brief Get the parameter name
    const std::string& name() const noexcept { return nm; }

    /// @brief `true` if this is a valid binding
    bool valid() const noexcept { return nm.size() > 0; }
};

inline InputBinding binding(std::string_view name) {
    return InputBinding(name);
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
class StageTransitionNode;

/// @brief Base class for inputs to allow type-independent handling
class AbstractInput {
public:
    /// @brief Gets the type of the input
    virtual GLSLType glType() const = 0;
    /// @brief Gets the node to which this input belongs
    virtual AbstractShaderNode* node() = 0;
    /// @brief Gets the output which is connected to this input
    /// @return A pointer to the output, or `nullptr`
    virtual AbstractOutput* source() = 0;
    /// @brief Gets the parameter binding for this input
    /// @return A pointer to the binding, or `nullptr`
    virtual const InputBinding* binding() const = 0;
    /// @brief Creates a @ref StageTransition node suitable for this input
    virtual StageTransitionNode* makeTransition() = 0;
};

/// @brief Base class for outputs to allow type-independent handling
class AbstractOutput {
public:
    /// @brief Gets the type of the output
    virtual GLSLType glType() const = 0;
    /// @brief Gets the node to which this output belongs
    virtual AbstractShaderNode* node() = 0;
    /// @brief Gets a vector of the input pins to which this output is connected
    virtual std::vector<AbstractInput*> targets() = 0;
    /// @brief `true` if this output is connected to another node
    virtual bool isConnected() const = 0;
};

/// @brief Flags indicating which shader stage a node may be used in
struct NodeStageValidity {
    /// @brief Internal enumeration
    enum T {
        /// @brief Valid for tessellation control
        TESS_CONTROL = 0x01,
        /// @brief Valid for tessellation evaluation
        TESS_EVAL    = 0x02,
        /// @brief Valid for mesh shaders
        MESH         = 0x04,
        /// @brief Valid for vertex shaders
        VERTEX       = 0x08,
        /// @brief Valid for fragment shaders
        FRAGMENT     = 0x10,
        /// @brief Valid for compute shaders
        COMPUTE      = 0x20,
        /// @brief Valid for all stages
        ALL          = 0xFF
    } /** @brief enum storage */ t = ALL;
    /// @brief Construct from enumeration type
    NodeStageValidity(T t) : t(t) {}
    /// @brief Construct from integer
    NodeStageValidity(int t) : t(T(t)) {}
    /// @brief Implicity convert to enumeration type
    operator T () const noexcept { return t; }
    /// @brief Set flags
    NodeStageValidity& operator |=(const NodeStageValidity& rhs) { t = T(int(t) | int(rhs.t)); return *this; }
    /// @brief Union flags
    NodeStageValidity operator |(const NodeStageValidity& rhs) { return T(int(t) | int(rhs.t)); }
    /// @brief Intersect flags
    NodeStageValidity& operator &=(const NodeStageValidity& rhs) { t = T(int(t) & int(rhs.t)); return *this; }
    /// @brief Intersect flags
    NodeStageValidity operator &(const NodeStageValidity& rhs) { return T(int(t) & int(rhs.t)); }
    /// @brief `true` if any flags are set
    operator bool () const noexcept { return t != 0; }
    /// @brief `true` if any of `flag` are set
    bool anySet(T flag) const noexcept { return (t & flag) != 0; }
    /// @brief `true` if all of `flag` are set
    bool allSet(T flag) const noexcept { return (t & flag) == flag; }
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
    /// @brief List of outputs
    std::vector<AbstractOutput*> outs;
    /// @brief Protected constructor
    HOTFISH_PUBLIC AbstractShaderNode(ShaderGraph* graph);

public:
    virtual ~AbstractShaderNode() {}
    /// @brief The node's input pins
    const std::vector<AbstractInput*>& inputs() const { return ins; }
    /// @brief The node's output pins
    const std::vector<AbstractOutput*>& outputs() const { return outs; }
    /// @brief Copy this node to another graph (without links)
    virtual AbstractShaderNode* copy(ShaderGraph* target) const = 0;
    /// @brief Which shader stages this node can be used in
    virtual NodeStageValidity stageValidity() const = 0;
    /// @brief Visitor pattern implementation
    virtual void receive(AbstractShaderNodeVisitor* visitor) = 0;
};

/// @brief Wrapper for shader node output properties
/// @tparam Value value type
template <typename Value>
class Output : public AbstractOutput {
    AbstractShaderNode* n;
    /// @brief Copy constructor
    Output(const Output& other) : Output() {}

public:
    Output() {
        n = AbstractShaderNode::context();
        n->addOutput(this);
    }
    /// @brief Gets the type of the output
    GLSLType glType() const override { return shader::glType<Value>(); }
    /// @brief Gets the node to which this output belongs
    AbstractShaderNode* node() override { return n; }
    std::vector<AbstractInput*> targets() override;
    bool isConnected() const override;
};

/// @brief Wrapper for shader node input properties
/// @tparam Value value type
template <typename Value>
class Input : public AbstractInput {
    AbstractShaderNode* n;
    Value value;
    InputBinding bind;
public:
    Input(const Input& other) : value(other.value), bind(other.bind) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a constant default value
    Input(const Value& defaultValue) : value(defaultValue) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding and no default value
    Input(InputBinding defaultBinding) : bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding, and a fall-back default value
    Input(const Value& defaultValue, InputBinding defaultBinding)
        : value(defaultValue), bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Gets the type of the input
    GLSLType glType() const override { return shader::glType<Value>(); }
    /// @brief Gets the node to which this input belongs
    AbstractShaderNode* node() override { return n; }
    /// @brief Gets the binding for this input
    const InputBinding* binding() const override { if (bind.valid()) return &bind; return nullptr; }
    /// @brief Get the default value for this input
    const Value& defaultValue() const noexcept { return value; }
    /// @brief Link this input to another node's output
    inline Output<Value>* operator = (Output<Value>* linkage);
    /// @brief Set this input's default value
    inline Value& operator = (const Value& value) { return this->value = value; }
    /// @brief Bind this input to a shader parameter or input
    inline InputBinding& operator=(const InputBinding& binding) { return this->bind = binding; }
    AbstractOutput* source() override;
    StageTransitionNode* makeTransition() override;
};

/// @brief Intermediate class for tagging vertex shader outputs
class VertexOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
 VertexOutput(ShaderGraph* graph) : AbstractShaderNode(graph) {}
};

/// @brief Intermediate class for tagging fragment shader outputs
class FragmentOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    FragmentOutput(ShaderGraph* graph) : AbstractShaderNode(graph) {}
};

/// @brief Intermediate class for tagging nodes that transition between shaders
class StageTransitionNode : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    StageTransitionNode(ShaderGraph* graph) : AbstractShaderNode(graph) {}
public:
    /// @brief The input of this transition
    virtual AbstractInput* input() = 0;
    /// @brief The output of this transition
    virtual AbstractOutput* output() = 0;
};

/// @brief Represents the scope of a binding based on its intended use case
struct BindingScope {
    /// @brief Internal enum type
    enum T {
        /// @brief static / texture data
        TEXTURE  = 0x00,
        /// @brief large data, typically stored in an SSBO
        OBJECT   = 0x10,
        /// @brief frame data, typically stored in a UBO
        FRAME    = 0x20,
        /// @brief per-material data, stored in fixed material UBO
        MATERIAL = 0x30,
        /// @brief per-vertex data, stored in the vertex attributes
        VERTEX   = 0x40,
        /// @brief dynamic / per-draw data, stored in push constants
        DYNAMIC  = 0x50,
        /// @brief shared with the CPU, typically for compute
        SHARED   = 0x60,
    } /** @brief storage for enum */ t;
    /// @brief Construct from a enumeration type
    BindingScope(T t) : t(t) {}
    /// @brief Implicit conversion to enumeration type
    operator T () const noexcept { return t; }
};

/// @brief Intermediate class for tagging nodes that bind to layouts
class BindingNode : public AbstractShaderNode {
protected:
    /// @brief Name to bind to
    std::string m_name;
    /// @brief Pass-through constructor
    BindingNode(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    /// @brief Copy constructor
    BindingNode(const BindingNode& other)
        : AbstractShaderNode(other.graph), m_name(other.m_name) {}

public:
    /// @brief Name this node binds to
    std::string_view name() const { return m_name; }
    /// @brief GLSL type of the value expected
    virtual GLSLType glType() const = 0;
    /// @brief Intended scope of the binding
    virtual BindingScope scope() const = 0;
    /// @brief Contract is that a BindingNode always has a single output
    virtual AbstractOutput* valueOutput() = 0;
    void receive(AbstractShaderNodeVisitor* visitor) override;
};

/// @brief Named variable definition
struct NameDef {
    /// @brief Variable type
    GLSLType type;
    /// @brief Name of the variable
    std::string name;

    NameDef() = default;
    /// @brief Construct from type and name
    NameDef(const GLSLType& type, std::string_view name): type(type), name(name) {}
};

/// @brief A list of vertex attributes
class VertexAttributes : public std::list<NameDef> {
public:
    /// @brief Add a new attribute to the list
    template <typename T> void add(std::string_view name) {
        emplace_back(NameDef { glType<T>(), name });
    }
};

class ShaderDef;

/// @brief A link from one node's output to another node's input
struct NodeLink {
    /// @brief The source (output value)
    AbstractOutput* source;
    /// @brief The target (input value)
    AbstractInput* target;
};

/// @brief A graph of shader nodes representing a pipeline of shader stages
class ShaderGraph {
    std::list<AbstractShaderNode*> m_nodes;
    std::list<NodeLink> m_links;

    template <typename Iterable, typename Item>
    int findIndex(const Iterable& list, const Item& item) {
        auto it = std::find(list.begin(), list.end(), item);
        if (it == list.end()) return -1;
        return std::distance(list.begin(), it);
    }

public:
    ShaderGraph() = default;

    /// @brief Copy constructor
    ShaderGraph(const ShaderGraph& other) {
        std::unordered_map<AbstractShaderNode*, AbstractShaderNode*> copies;
        for (auto n : other.m_nodes)
            copies.insert_or_assign(n, n->copy(this));
        for (auto& l : other.m_links) {
            auto sno = l.source->node();
            auto tno = l.target->node();
            auto snc = copies[sno];
            auto tnc = copies[tno];
            auto sid = findIndex(sno->outputs(), l.source);
            auto tid = findIndex(tno->inputs(), l.target);
            m_links.push_back({ snc->outputs()[sid], tnc->inputs()[tid] });
        }
    }

    /// @brief Default move constructor
    ShaderGraph(ShaderGraph&& other) = default;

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
        Node* n = new Node(this, std::forward<Args>(args)...);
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

    /// @brief Sandwich a node (or nodes) between two linked nodes
    ///
    /// This will rewire `oldInput` to `newOutput`, and wire the output that currently
    /// connects to `oldInput` (if any such exists) to `newInput`.
    /// @param newInput Input to the inserted subgraph
    /// @param newOutput Output of the inserted subgraph
    /// @param oldInput Input before which the subgraph is inserted
    inline void sandwich(AbstractInput* newInput, AbstractOutput* newOutput, AbstractInput* oldInput) {
        for (auto& l : m_links) {
            if (l.target == oldInput)
                l.target = newInput;
        }
        m_links.push_back({ newOutput, oldInput });
    }

    /// @brief List of nodes in the graph
    const std::list<AbstractShaderNode*>& nodes() const { return m_nodes; }
    /// @brief List of links between nodes
    const std::list<NodeLink>& links() const { return m_links; }

    /// @brief Compile this graph to a shader definition
    HOTFISH_PUBLIC ShaderDef compile(const std::list<NameDef>& vertexAttributes) const;

    /// @brief Sample a texture
    /// @param uri Texture image URI
    /// @param uv UV coordinates
    template <typename UV = Missing>
    inline Output<Vec4f>* tex(std::string_view uri, UV uv = UV());

    /// @brief Render a fragment
    /// @param color Color to render
    inline Output<Vec4f>* frag(Output<Vec4f>* color);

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
    inline Output<Vec4f>* pbr(BC bc = BC(), M m = M(), R r = R(), IOR ior = IOR(), A a = A(), N n = N());

    /// @brief Convert a vector in local (model) space to world space
    /// @param vector Input vector
    /// @return Reference to output pin
    inline Output<Vec3f>* localToWorld(Output<Vec3f>* vector);

    /// @brief Convert a vec4 to a vec3
    inline Output<Vec3f>* vec3(Output<Vec4f>* vector);
};

struct ExecutableShaderStage;
struct ShaderStageDefImpl;
struct DynamicStructArray;

/// @brief Layout of a data structure passed to shaders
struct StructureLayout {
    /// @brief Iterator type
    using iterator = typename std::vector<NameDef>::iterator;
    /// @brief Const iterator type
    using const_iterator = typename std::vector<NameDef>::const_iterator;

    /// @brief Add a member with the specified type name name
    HOTFISH_PUBLIC void add(const GLSLType& type, std::string_view name);
    /// @brief Add a `NameDef`
    void add(const NameDef& def) { add(def.type, def.name); }
    /// @brief Add from a tuple
    template <typename T1, typename T2>
    void add(const std::tuple<T1, T2>& t) { add(std::get<0>(t), std::get<1>(t)); }
    /// @brief Add by type
    template <typename T>
    void add(std::string_view name) { add(glType<T>(), name); }
    /// @brief Add from an iterator range
    template <typename It>
    void add(It begin, It end) {
        for (auto it = begin; it != end; ++ it)
            add(*it);
    }

    /// @brief Optimize the layout for memory consumption by reordering parameters
    HOTFISH_PUBLIC void optimize();

    /// @brief Get the index of the named member within the structure
    inline std::size_t indexOf(std::string_view name) const {
        auto it =
            std::find_if(m_defs.begin(), m_defs.end(),
                         [&name](const auto& it) { return it.name == name; });
        if (it == m_defs.end())
            throw std::out_of_range(std::string("parameter not found: ") +
                                    std::string(name));
        return it - m_defs.begin();
    }

    /// @brief Get the byte offset of the parameter at `index`
    ///
    /// As a special case, passing in `parameters.size()` will return the size
    /// of the structure.
    /// @param index Index of the parameter, or `parameters.size()`
    /// @return The byte-offset of the parameter from the start of the structure
    HOTFISH_PUBLIC std::size_t offsetOf(int index) const {
        return m_offsets[index];
    }
    /// @brief Get the byte offset of the named parameter
    /// @param name Parameter name
    /// @return The byte-offset of the parameter from the start of the structure
    inline std::size_t offsetOf(std::string_view name) const {
        return offsetOf(indexOf(name));
    }

    /// @brief Return the size of the structure in bytes
    inline std::size_t byteSize() const { return m_bytesize; }

    /// @brief Return the padding at the end of the structure in bytes
    inline std::size_t pad() const {
        return byteSize() - offsetOf(size() - 1);
    }

    /// @brief Number of members in the structure
    inline std::size_t size() const { return m_defs.size(); }

    /// @brief Create an in-memory array of this structure
    DynamicStructArray createArray(std::size_t n) const;

    /// @brief Implicit conversion to a vector of `NameDef`
    operator const std::vector<NameDef>& () const { return m_defs; }

    /// @brief Beginning of the definitions
    iterator begin() { return m_defs.begin(); }
    /// @brief End of the definitions
    iterator end() { return m_defs.end(); }
    /// @brief Beginning of the definitions
    const_iterator begin() const { return m_defs.begin(); }
    /// @brief End of the definitions
    const_iterator end() const { return m_defs.end(); }
    /// @brief Beginning of the definitions
    const_iterator cbegin() const { return m_defs.begin(); }
    /// @brief End of the definitions
    const_iterator cend() const { return m_defs.begin(); }

private:
    std::vector<NameDef> m_defs;
    std::vector<std::size_t> m_offsets;
    std::size_t m_bytesize;
};

/// @brief An array of in-memory structures, with layout defined by `StructureLayout`
class DynamicStructArray {
public:
    /// @brief Proxy for an element of the array
    template <typename RefType>
    class ArrayElementRef {
        friend class DynamicStructArray;
        RefType ref;
        std::size_t baseOfs;
        ArrayElementRef(RefType ref, std::size_t baseOfs) : ref(ref), baseOfs(baseOfs) {}
    public:
        /// @brief Gets the specified member of the indicated type
        template <typename T>
        T& as(std::string_view member) {
            std::size_t ofs = baseOfs + ref.layout.offsetOf(member);
            return *reinterpret_cast<T*>(ref.data.get() + ofs);
        }
    };

    /// @brief Construct a new array with the given layout
    DynamicStructArray(const StructureLayout& layout, std::size_t n)
        : layout(layout), data(std::make_shared<char>(layout.byteSize() * n)) {
    }

    /// @brief Gets the structure at `index`
    ArrayElementRef<DynamicStructArray&> operator [](int index) {
        return ArrayElementRef<DynamicStructArray&>(*this, index * layout.byteSize());
    }

    /// @brief Gets the structure at `index`
    ArrayElementRef<const DynamicStructArray&> operator[](int index) const {
        return ArrayElementRef<const DynamicStructArray&>(*this, index * layout.byteSize());
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    T& operator ()(int index, std::string_view member) {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        return *reinterpret_cast<T*>(data.get() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    const T& operator()(int index, std::string_view member) const {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        return *reinterpret_cast<const T*>(data.get() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    T& operator()(int index, int member) {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        return *reinterpret_cast<T*>(data.get() + ofs);
    }

    /// @brief Get a reference to `member` of the array element at `index`
    template <typename T>
    const T& operator()(int index, int member) const {
        std::size_t ofs = index * layout.byteSize() + layout.offsetOf(member);
        return *reinterpret_cast<const T*>(data.get() + ofs);
    }

private:
    StructureLayout layout;
    std::shared_ptr<char> data;
};

inline DynamicStructArray StructureLayout::createArray(std::size_t n) const {
    return DynamicStructArray(*this, n);
}

/// @brief Data structures for a pipeline involving multiple shaders
struct PipelineConfiguration {
    /// @brief Parameters for the pipeline
    StructureLayout parameters;
    /// @brief Push constants for the pipeline
    StructureLayout pushConstants;
    /// @brief Texture slots for the pipeline
    std::vector<std::string> textureSlots;
};

/// @brief A shader stage definition (e.g. fragment shader) - semi-compiled
struct ShaderStageDef {
    /// @brief The shader definition
    ShaderDef* shaderDef;

    /// @brief ShaderType -- note this is duplicative of the definition in the main hotfish header
    enum ShaderType {
        vertexShader                = 0x00000008,
        tesselationControlShader    = 0x00000010,
        tesselationEvaluationShader = 0x00000020,
        fragmentShader              = 0x00000080,
        computeShader               = 0x00000800,
    } /** @brief Type of shader */ type;

    /// @brief Construct a new stage of a given type
    HOTFISH_PUBLIC ShaderStageDef(ShaderDef* def, ShaderType type);
    /// @brief Copy constructor
    HOTFISH_PUBLIC ShaderStageDef(const ShaderStageDef& other);
    /// @brief Move constructor
    ShaderStageDef(ShaderStageDef&& other) = default;
    /// @brief Destructor
    HOTFISH_PUBLIC ~ShaderStageDef();

    /// @brief Bind to parameters, producing an executable stage
    ExecutableShaderStage bind(const PipelineConfiguration& pipeline) const;

    /// @brief Stage inputs
    std::vector<NameDef> inputs;
    /// @brief Stage outputs
    std::vector<NameDef> outputs;
    /// @brief Private implementation data
    std::unique_ptr<ShaderStageDefImpl> impl;
};

/// @brief A fully-bound shader stage which can be compiled to SPIRV
///
/// This object carries references and should not be stored long-term.
struct ExecutableShaderStage {
    /// @brief Reference to the stage definition
    const ShaderStageDef& def;
    /// @brief Reference to the parameter layout
    const PipelineConfiguration& pipeline;

    /// @brief Get the SPIR-V intermediate code
    HOTFISH_PUBLIC std::vector<uint32_t> spirv() const;
};

inline ExecutableShaderStage ShaderStageDef::bind(const PipelineConfiguration& layout) const {
    return ExecutableShaderStage { *this, layout };
}

/// @brief A shader definition (semi-compiled multi-stage shader with metadata)
class ShaderDef {
public:
    /// @brief Pointer to a stage
    using StagePtr = typename std::list<ShaderStageDef>::iterator;
    /// @brief The stages in this shader
    std::list<ShaderStageDef> stages;
    /// @brief Shader parameters
    std::vector<NameDef> parameters;
    /// @brief Shader push constants
    std::vector<NameDef> pushConstants;
    /// @brief Texture slots
    std::vector<std::string> textures;

    /// @brief Add a new stage of a specific type
    inline StagePtr add(ShaderStageDef::ShaderType type) {
        stages.emplace_back(this, type);
        return --stages.end();
    }

    ShaderDef() : stages(), parameters(), pushConstants(), textures() {}
    /// @brief Copy constructor
    ShaderDef(const ShaderDef& other)
        : stages(other.stages),
          parameters(other.parameters),
          pushConstants(other.pushConstants) {
        for (auto& s : stages) s.shaderDef = this;
    }
    /// @brief Move constructor
    ShaderDef(ShaderDef&& other)
        : stages(std::move(other.stages)),
          parameters(std::move(other.parameters)),
          pushConstants(std::move(other.pushConstants)) {
        for (auto& s : stages) s.shaderDef = this;
    }
};

/// @brief Convenience method to construct @ref hotfish::Shader objects
inline std::vector<uint32_t> toSpirv(const ExecutableShaderStage& stage) {
    return stage.spirv();
}

/// @brief Link an input to an output
template <typename Value>
inline Output<Value>* Input<Value>::operator=(Output<Value>* linkage) {
    n->graph->link(linkage, this);
    return linkage;
}

template <typename Value>
AbstractOutput* Input<Value>::source() {
    for (auto& l : n->graph->links())
        if (l.target == this) return l.source;
    return nullptr;
}

template <typename Value>
inline std::vector<AbstractInput*> Output<Value>::targets() {
    std::vector<AbstractInput*> ins;
    for (auto& l : n->graph->links())
        if (l.source == this) ins.push_back(l.target);
    return ins;
}

template <typename Value>
inline bool Output<Value>::isConnected() const {
    for (auto& l : n->graph->links())
        if (l.source == this) return true;
    return false;
}

class StageTransitionNode;
class TextureSample;
class PhysicallyBasedMaterial;
class Vec3FromVec4;
class Vec4FromVec3;
class LocalToWorld;
class VertexPosition;
class FragmentColor;

/// @brief ABC for a shader node visitor
class AbstractShaderNodeVisitor {
public:
    /// @brief Visit a texture sample node
    virtual void visit(TextureSample* node) = 0;
    /// @brief Visit a PBR node
    virtual void visit(PhysicallyBasedMaterial* node) = 0;
    /// @brief Visit a stage transition node
    virtual void visit(StageTransitionNode* node, const GLSLType& glType) = 0;
    /// @brief Visit a vec4(vec3, k) node
    virtual void visit(Vec4FromVec3* node) = 0;
    /// @brief Visit a v4.xyz node
    virtual void visit(Vec3FromVec4* node) = 0;
    /// @brief Visit a local-to-world transform
    virtual void visit(LocalToWorld* node) = 0;
    /// @brief Visit a gl_Position node
    virtual void visit(VertexPosition* node) = 0;
    /// @brief Visit a gl_FragColor node
    virtual void visit(FragmentColor* node) = 0;
    /// @brief Visit a binding node
    virtual void visit(BindingNode* node) = 0;
};

/// @brief Sample from a texture
class TextureSample : public AbstractShaderNode {
    friend class ShaderGraph;
    TextureSample(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    TextureSample(ShaderGraph* graph, const TextureSample& other)
        : AbstractShaderNode(graph),
          image(other.image),
          uv(other.uv) {}

   public:
    /// @brief URI identifying the image
    Input<ImageUri> image = binding("texture");
    /// @brief UV coordinates to sample
    Input<Vec2f> uv = binding("uv");
    /// @brief Default color if no texture is set
    Input<Vec4f> defaultColor = Vec4f(0.5f, 0.5f, 0.5f, 1.0f);
    /// @brief The RGBA output
    Output<Vec4f> rgba;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<TextureSample, const TextureSample&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::FRAGMENT;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

template <typename UV>
inline Output<Vec4f>* ShaderGraph::tex(std::string_view uri, UV uv) {
    auto tex = add<TextureSample>();
    tex->image = binding(uri); 
    if constexpr(!is_missing(uv)) tex->uv = uv;
    return &tex->rgba;
}

/// @brief Implements shading based on bidirectional scattering distribution functions (BSDF)
class PhysicallyBasedMaterial : public AbstractShaderNode {
    friend class ShaderGraph;
    PhysicallyBasedMaterial(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    PhysicallyBasedMaterial(ShaderGraph* graph,
                            const PhysicallyBasedMaterial& other)
        : AbstractShaderNode(graph),
          baseColor(other.baseColor),
          metallic(other.metallic),
          roughness(other.roughness),
          IOR(other.IOR),
          alpha(other.alpha),
          normal(other.normal) {}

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

    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<PhysicallyBasedMaterial, const PhysicallyBasedMaterial&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); };
};

template <typename BC, typename M, typename R, typename IOR, typename A, typename N>
inline Output<Vec4f>* ShaderGraph::pbr(BC bc, M m, R r, IOR ior, A a, N n) {
    auto node = add<PhysicallyBasedMaterial>();
    if constexpr (!is_missing(bc))
        if constexpr(std::is_same_v<BC, Vec3f>)
            node->baseColor = bc;
        else
            node->baseColor = vec3(bc);
    if constexpr (!is_missing(m)) node->metallic = m;
    if constexpr (!is_missing(r)) node->roughness = r;
    if constexpr (!is_missing(ior)) node->IOR = ior;
    if constexpr (!is_missing(a)) node->alpha = a;
    if constexpr (!is_missing(n)) node->normal = n;
    return &node->color;
}

/// @brief Node representing a transition between shader stages
/// @tparam TValue Type of value being passed between stages
template <typename TValue>
class StageTransition : public StageTransitionNode {
    friend class ShaderGraph;
    StageTransition(ShaderGraph* graph) : StageTransitionNode(graph) {}
    StageTransition(ShaderGraph* graph, const StageTransition& other)
        : StageTransitionNode(graph), in(other.in) {}
public:
    /// @brief Input to the next stage
    Input<TValue> in = TValue();
    /// @brief Output from the previous stage
    Output<TValue> out;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<StageTransition, const StageTransition&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this, glType<TValue>());
    };
    AbstractInput* input() override { return &in; }
    AbstractOutput* output() override { return &out; }
};

/// @brief Construct a vec4 from a vec3 plus a w coordinate
class Vec4FromVec3 : public AbstractShaderNode {
    friend class ShaderGraph;
    Vec4FromVec3(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    Vec4FromVec3(ShaderGraph* graph, const Vec4FromVec3& other)
        : AbstractShaderNode(graph), xyz(other.xyz), w(other.w) {}
public:
    /// @brief The xyz coordinates
    Input<Vec3f> xyz = Vec3f(0, 0, 0);
    /// @brief The w coordinate
    Input<float> w = 1;
    /// @brief The vec4 output
    Output<Vec4f> xyzw;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<Vec4FromVec3, const Vec4FromVec3&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Construct a vec3 from a vec4
class Vec3FromVec4 : public AbstractShaderNode {
    friend class ShaderGraph;
    Vec3FromVec4(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    Vec3FromVec4(ShaderGraph* graph, const Vec3FromVec4& other)
        : AbstractShaderNode(graph), xyzw(other.xyzw) {}

   public:
    /// @brief The vec4 input
    Input<Vec4f> xyzw = Vec4f(0, 0, 0, 0);
    /// @brief The xyz coordinates
    Output<Vec3f> xyz;
    /// @brief The w coordinate
    Output<float> w;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<Vec3FromVec4, const Vec3FromVec4&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

inline Output<Vec3f>* ShaderGraph::vec3(Output<Vec4f>* v4) {
    auto n = add<Vec3FromVec4>();
    n->xyzw = v4;
    return &n->xyz;
}

/// @brief Shader node that converts local coordinates to world coordinates
///
/// This is equivalent to multiplying by the Model matrix
class LocalToWorld : public AbstractShaderNode {
    friend class ShaderGraph;
    LocalToWorld(ShaderGraph* graph) : AbstractShaderNode(graph) {}
    LocalToWorld(ShaderGraph* graph, const LocalToWorld& other)
        : AbstractShaderNode(graph), local(other.local) {}
public:
    /// @brief Local coordinate
    Input<Vec3f> local = Vec3f(0, 0, 0);
    /// @brief World coordinate
    Output<Vec3f> world;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<LocalToWorld, const LocalToWorld&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT | NodeStageValidity::VERTEX; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

inline Output<Vec3f>* ShaderGraph::localToWorld(Output<Vec3f>* vector) {
    auto ltw = add<LocalToWorld>();
    ltw->local = vector;
    return &ltw->world;
}

/// @brief Terminal node representing the vertex position output from the vertex
/// shader
class VertexPosition : public VertexOutput {
    friend class ShaderGraph;
    VertexPosition(ShaderGraph* graph) : VertexOutput(graph) {}
    VertexPosition(ShaderGraph* graph, const VertexPosition& other) 
        : VertexOutput(graph), position(other.position) { }

public:
    /// @brief Vertex position
    Input<Vec4f> position = Vec4f(0, 0, 0, 0);

    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<VertexPosition, const VertexPosition&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Terminal node representing color output from the fragment shader
class FragmentColor : public FragmentOutput {
    friend class ShaderGraph;
    FragmentColor(ShaderGraph* graph) : FragmentOutput(graph) {}
    FragmentColor(ShaderGraph* graph, const FragmentColor& other)
        : FragmentOutput(graph), color(other.color) {}

public:
    /// @brief Fragment color
    Input<Vec4f> color = Vec4f(0.5f, 0.5f, 0.5f, 1.0f);

    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<FragmentColor, const FragmentColor&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

inline Output<Vec4f>* ShaderGraph::frag(Output<Vec4f>* color) {
    auto node = add<FragmentColor>();
    return node->color = color;
}

inline void BindingNode::receive(AbstractShaderNodeVisitor* visitor) {
    return visitor->visit(this);
}

/// @brief Binding to a shader parameter
template <typename Value>
class ParameterBinding : public BindingNode {
    friend class ShaderGraph;
    ParameterBinding(ShaderGraph* graph, std::string_view name): BindingNode(graph) { m_name = name; }
    ParameterBinding(ShaderGraph* graph, const ParameterBinding& other)
        : BindingNode(graph) { m_name = other.m_name; }
public:
    /// @brief Value of the parameter
    Output<Value> value;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<ParameterBinding, const ParameterBinding&>(*this);
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return shader::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::MATERIAL; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
};

/// @brief Binding to a vertex attribute
template <typename Value>
class VertexAttributeBinding : public BindingNode {
    friend class ShaderGraph;
    VertexAttributeBinding(ShaderGraph* graph, std::string_view name) : BindingNode(graph) { m_name = name; }
    VertexAttributeBinding(ShaderGraph* graph, const VertexAttributeBinding& other)
        : BindingNode(graph) { m_name = other.m_name; }
public:
    /// @brief Value of the parameter
    Output<Value> value;
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<VertexAttributeBinding, const VertexAttributeBinding&>(*this);
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return shader::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::VERTEX; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
};

template <typename Value>
StageTransitionNode* Input<Value>::makeTransition() {
    using TransitionType = StageTransition<Value>;
    auto xn = node()->graph->template add<TransitionType>();
    node()->graph->sandwich(&xn->in, &xn->out, this);
    return xn;
}

} // namespace shader
} // namespace hotfish

namespace std {

/// @brief Hash function for @ref hotfish::shader::GLSLType
template<> struct hash<hotfish::shader::GLSLType> {
    /// @brief Gets the hash code for the `GLSLType` object
    std::size_t operator ()(const hotfish::shader::GLSLType& t) const {
        std::size_t h = std::hash<std::string>()(t.baseType);
        for (auto d : t.arrayDims)
            h ^= d + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

}

#endif // INC_HOTFISH_SHADERGRAPH_HPP
