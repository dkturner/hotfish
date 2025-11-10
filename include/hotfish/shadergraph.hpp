#ifndef INC_HOTFISH_SHADERGRAPH_HPP
#define INC_HOTFISH_SHADERGRAPH_HPP

#include <list>
#include <memory>
#include <string>
#include <vector>
#include <hotfish/platform.hpp>
#include <hotfish/dynstruct.hpp>
#include <hotfish/linalg.hpp>
#include <hotfish/color.hpp>

/// \file shadergraph.hpp

namespace hotfish {

/**
 * \namespace shader
 * \brief Classes for constructing shader graphs
 * 
 * 
 */
namespace shader {

/// @brief Binary operator types for @ref hotfish::shader::BinaryOperation nodes
enum class BinaryOperator {
    multiply = '*',  ///< multiplication
    divide   = '/',  ///< division
    add      = '+',  ///< addition
    subtract = '-',  ///< subtraction
    pow      = '^'   ///< exponentiation
};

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

/// @brief Short hand for assigning a default binding to a node input
/// @param name Parameter name to bind to
/// @return An @ref hotfish::shader::InputBinding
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

/// @brief Abstract base class for inputs and outputs of nodes
class AbstractNodePin {
public:
    /// @brief Get the name of this pin
    virtual std::string_view name() const = 0;
};

/// @brief Base class for inputs to allow type-independent handling
class AbstractInput : public AbstractNodePin {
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
class AbstractOutput : public AbstractNodePin {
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

    std::string nodeName;

protected:
    /// @brief Shader graph to which this node belongs
    ShaderGraph* graph;
    /// @brief List of inputs
    std::vector<AbstractInput*> ins;
    /// @brief List of outputs
    std::vector<AbstractOutput*> outs;
    /// @brief Protected constructor
    HOTFISH_PUBLIC AbstractShaderNode(ShaderGraph* graph, std::string_view name);

public:
    AbstractShaderNode(const AbstractShaderNode& other) = delete;
    virtual ~AbstractShaderNode() {}
    /// @brief Get the name of this node
    const std::string& name() const { return nodeName; }
    /// @brief Set the name of this node
    /// @param newName The new name to set
    virtual void setName(std::string_view newName) { nodeName = newName; }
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
    std::string pinName;

public:
    /// @brief Construct with a name
    /// @param name pin name
    Output(std::string_view name) : pinName(name) {
        n = AbstractShaderNode::context();
        n->addOutput(this);
    }
    /// @brief Copy constructor
    Output(const Output& other) : Output(other.pinName) {}
    std::string_view name() const override { return pinName; }
    /// @brief Gets the type of the output
    GLSLType glType() const override { return hotfish::glType<Value>(); }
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
    std::string pinName;
    Value value;
    InputBinding bind;
public:
    /// @brief Copy constructor
    Input(const Input& other) : value(other.value), bind(other.bind), pinName(other.pinName) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a constant default value
    Input(std::string_view name, const Value& defaultValue) : pinName(name), value(defaultValue) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding and no default value
    Input(std::string_view name, InputBinding defaultBinding) : pinName(name), bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    /// @brief Define an input with a default binding, and a fall-back default value
    Input(std::string_view name, const Value& defaultValue, InputBinding defaultBinding)
        : pinName(name), value(defaultValue), bind(defaultBinding) {
        n = AbstractShaderNode::context();
        n->addInput(this);
    }
    std::string_view name() const override { return pinName; }
    /// @brief Gets the type of the input
    GLSLType glType() const override { return hotfish::glType<Value>(); }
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
    VertexOutput(ShaderGraph* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
};

/// @brief Intermediate class for tagging fragment shader outputs
class FragmentOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    FragmentOutput(ShaderGraph* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
};

/// @brief Intermediate class for tagging nodes that transition between shaders
class StageTransitionNode : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    StageTransitionNode(ShaderGraph* graph) : AbstractShaderNode(graph, "Stage Transition") {}
public:
    /// @brief ID that can be used to track the variable between stages
    std::string id = uniqueId();
    /// @brief The input of this transition
    virtual AbstractInput* input() = 0;
    /// @brief The output of this transition
    virtual AbstractOutput* output() = 0;
};

/// @brief Represents the scope of a binding based on its intended use case
enum class BindingScope {
    TEXTURE  = 0x00, ///< static / texture data
    OBJECT   = 0x10, ///< large data, typically stored in an SSBO
    FRAME    = 0x20, ///< frame data, typically stored in a UBO
    MATERIAL = 0x30, ///< per-material data, stored in fixed material UBO
    VERTEX   = 0x40, ///< per-vertex data, stored in the vertex attributes
    DYNAMIC  = 0x50, ///< dynamic / per-draw data, stored in push constants
    SHARED   = 0x60  ///< shared with the CPU, typically for compute
};

/// @brief Intermediate class for tagging nodes that bind to layouts
class BindingNode : public AbstractShaderNode {
protected:
    /// @brief Name to bind to
    std::string m_name;
    /// @brief Pass-through constructor
    BindingNode(ShaderGraph* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
    /// @brief Copy constructor
    BindingNode(const BindingNode& other)
        : AbstractShaderNode(other.graph, other.name()), m_name(other.m_name) {}

public:
    /// @brief Name this node binds to
    std::string_view bindingName() const { return m_name; }
    /// @brief GLSL type of the value expected
    virtual GLSLType glType() const = 0;
    /// @brief Intended scope of the binding
    virtual BindingScope scope() const = 0;
    /// @brief Contract is that a BindingNode always has a single output
    virtual AbstractOutput* valueOutput() = 0;
    void receive(AbstractShaderNodeVisitor* visitor) override;
};

/// @brief Binary operation
class BinaryOperation : public AbstractShaderNode {
    friend class ShaderGraph;
protected:
    /// @brief Construct with a graph and operator type
    BinaryOperation(ShaderGraph* graph, BinaryOperator op) 
        : AbstractShaderNode(graph, std::string(1, char(op))), op(op) {}
    /// @brief Construct with a graph and a reference operation to copy
    BinaryOperation(ShaderGraph* graph, const BinaryOperation& other)
        : AbstractShaderNode(graph, other.name()), op(other.op) {}

public:
    /// @brief The operator to apply
    BinaryOperator op = BinaryOperator::add;
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override;
    /// @brief Get the type of the operands
    virtual GLSLType operandsType() const = 0;
};

/// @brief A binary operation on a specific operand type
/// @tparam Operand The operand type
template <typename Operand>
class TypedBinaryOperation : public BinaryOperation {
    friend class ShaderGraph;
    TypedBinaryOperation(ShaderGraph* graph, BinaryOperator op)
        : BinaryOperation(graph, op) {}
    TypedBinaryOperation(ShaderGraph* graph, const TypedBinaryOperation& other)
        : BinaryOperation(graph, other) {}
public:
    /// @brief The first input
    Input<Operand> in1 = {"in1", Operand()};
    /// @brief The second input
    Input<Operand> in2 = {"in2", Operand()};
    /// @brief the output
    Output<Operand> out = {"out"};
    AbstractShaderNode* copy(ShaderGraph* target) const override;
    /// @brief Gets the type of the operands
    GLSLType operandsType() const override { return glType<Operand>(); }
};

/// @brief An array lookup (indexing) operation
class ArrayLookup : public AbstractShaderNode {
    friend class ShaderGraph;
protected:
    /// @brief Construct with a graph
    ArrayLookup(ShaderGraph* graph) : AbstractShaderNode(graph, "Array Lookup") {}
    /// @brief Construct with a graph and a reference operation to copy
    ArrayLookup(ShaderGraph* graph, const ArrayLookup& other)
        : AbstractShaderNode(graph, other.name()) {}

public:
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor);
    /// @brief Get a reference to the array input
    inline AbstractInput& array() { return getArray(); }
    /// @brief Get a reference to the index input
    inline AbstractInput& index() { return getIndex(); }
    /// @brief Get a reference to the result output
    inline AbstractOutput& result() { return getResult(); }

protected:
    /// @brief Get a reference to the array input
    virtual AbstractInput& getArray() = 0;
    /// @brief Get a reference to the index input
    virtual AbstractInput& getIndex() = 0;
    /// @brief Get a reference to the result output
    virtual AbstractOutput& getResult() = 0;
};


/// @brief Tagging type for parameter array references
class ArrayRef : public std::string {};

} /** @brief glType of array references */
template<> inline GLSLType glType<shader::ArrayRef>() { return { "_array", {}}; }
namespace shader {


/// @brief Lookup (index) into a typed array
/// @tparam T Type of elements in the array
template <typename T>
class TypedArrayLookup : public ArrayLookup {
    friend class ShaderGraph;
    TypedArrayLookup(ShaderGraph* graph) : ArrayLookup(graph) {}
    TypedArrayLookup(ShaderGraph* graph, const TypedArrayLookup& other)
        : ArrayLookup(graph, other), array(other.array), index(other.index) {}
public:
    /// @brief The array to index
    Input<ArrayRef> array = {"array", ArrayRef {}};
    /// @brief The index into the array
    Input<int> index = {"index", 0};
    /// @brief The item in `array` at position `index`
    Output<T> item = {"item"};
    AbstractShaderNode* copy(ShaderGraph* target) const override;
protected:
    AbstractInput& getArray() override { return array; }
    AbstractInput& getIndex() override { return index; }
    AbstractOutput& getResult() override { return item; }
};

// forward declarations of the concrete node types
class StageTransitionNode;
class TextureSample;
class PhysicallyBasedMaterial;
class Vec4Split;
class MakeVec4;
class Vec3Split;
class MakeVec3;
class RGBSplit;
class MakeRGB;
class RGBASplit;
class MakeRGBA;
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
    /// @brief Visit a vec4 split-to-components node
    virtual void visit(Vec4Split* node) = 0;
    /// @brief Visit a vec4 constructor node
    virtual void visit(MakeVec4* node) = 0;
    /// @brief Visit a vec3 split-to-components node
    virtual void visit(Vec3Split* node) = 0;
    /// @brief Visit a vec3 constructor node
    virtual void visit(MakeVec3* node) = 0;
    /// @brief Visit an RGB split-to-components node
    virtual void visit(RGBSplit* node) = 0;
    /// @brief Visit an RGB constructor node
    virtual void visit(MakeRGB* node) = 0;
    /// @brief Visit an RGBA split-to-components node
    virtual void visit(RGBASplit* node) = 0;
    /// @brief Visit an RGBA constructor node
    virtual void visit(MakeRGBA* node) = 0;
    /// @brief Visit a float binary operator
    virtual void visit(BinaryOperation* node) = 0;
    /// @brief Visit an array lookup
    virtual void visit(ArrayLookup* node) = 0;
    /// @brief Visit a local-to-world transform
    virtual void visit(LocalToWorld* node) = 0;
    /// @brief Visit a gl_Position node
    virtual void visit(VertexPosition* node) = 0;
    /// @brief Visit a gl_FragColor node
    virtual void visit(FragmentColor* node) = 0;
    /// @brief Visit a binding node
    virtual void visit(BindingNode* node) = 0;
};

inline void BinaryOperation::receive(AbstractShaderNodeVisitor* visitor) {
    visitor->visit(this);
}

inline void ArrayLookup::receive(AbstractShaderNodeVisitor* visitor) {
    visitor->visit(this);
}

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
        *this = other;
    }

    /// @brief Default move constructor
    ShaderGraph(ShaderGraph&& other) = default;

    ~ShaderGraph() {
        for (auto n : m_nodes)
            delete n;
    }

    /// @brief Copy assignment
    ShaderGraph& operator = (const ShaderGraph& other) {
        std::unordered_map<AbstractShaderNode*, AbstractShaderNode*> copies;
        for (auto n : other.m_nodes) copies.insert_or_assign(n, n->copy(this));
        for (auto& l : other.m_links) {
            auto sno = l.source->node();
            auto tno = l.target->node();
            auto snc = copies[sno];
            auto tnc = copies[tno];
            auto sid = findIndex(sno->outputs(), l.source);
            auto tid = findIndex(tno->inputs(), l.target);
            m_links.push_back({snc->outputs()[sid], tnc->inputs()[tid]});
        }
        return *this;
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
    HOTFISH_PUBLIC ShaderDef compile(const VertexAttributes& vertexAttributes) const;

    /// @brief Compile this graph to a shader definition
    /// @tparam ...Args Argument types, should be of type `NameDef`
    /// @param ...args `NameDef`s for each of the vertex attributes
    /// @return A @see ShaderDef
    template <typename... Args>
    auto compile(Args&&... args) const
        -> std::enable_if_t<(std::is_convertible_v<Args, NameDef> && ...), ShaderDef>;

    /// @brief Sample a texture
    /// @param uri Texture image URI
    /// @param uv UV coordinates
    template <typename UV = Missing>
    inline Output<RGBA>* tex(std::string_view uri, UV uv = UV());

    /// @brief Render a fragment
    /// @param color Color to render
    inline Output<RGBA>* frag(Output<RGBA>* color);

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
    inline Output<RGBA>* pbr(BC bc = BC(), M m = M(), R r = R(), IOR ior = IOR(), A a = A(), N n = N());

    /// @brief Bind to a shader parameter of a given type
    template <typename Value>
    inline Output<Value>* param(std::string_view name);

    /// @brief Split a 4-vector into its components
    inline Vec4Split* split(Output<Vec4f>* output);
    /// @brief Split a 3-vector into its components
    inline Vec3Split* split(Output<Vec3f>* output);
    /// @brief Split a 3-vector into its components
    inline RGBSplit*  split(Output<RGB>* output);
    /// @brief Split a 4-vector into its components
    inline RGBASplit* split(Output<RGBA>* output);
    /// @brief Make an RGB color from its components
    inline Output<RGB>* makeRGB(Output<float>* r, Output<float>*g, Output<float>*b);
    /// @brief Take the RGB components of an RGBA color
    inline Output<RGB>* toRGB(Output<RGBA>* rgba);

    /// @brief Convert a vector in local (model) space to world space
    /// @param vector Input vector
    /// @return Reference to output pin
    inline Output<Vec3f>* localToWorld(Output<Vec3f>* vector);

    /// @brief Look up (index) an element of an array
    template <typename T, typename A, typename I>
    inline Output<T>* lookup(A array, I index);

    /// @brief Get the value of a vertex attribute
    /// @tparam T Type of the attribute
    /// @param name Name of the attribute
    /// @return A pointer to an output providing the attribute value
    template <typename T>
    inline Output<T>* vertexAttr(std::string_view name);

    /// @brief Multiply two values together
    ///
    /// For vector types, this means componentwise multiplication
    template <typename Operand>
    inline Output<Operand>* mul(Output<Operand>* x1, Output<Operand>* x2) {
        auto n = add<TypedBinaryOperation<Operand>>(BinaryOperator::multiply);
        n->in1 = x1;
        n->in2 = x2;
        return &n->out;
    }
};

struct ExecutableShaderStage;
struct ShaderStageDefImpl;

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

    /// @brief Generate DOT code for visualizing the final graph
    HOTFISH_PUBLIC std::string dotGraph() const;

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

    /// @brief Get the GLSL source code
    HOTFISH_PUBLIC std::string glsl() const;
    /// @brief Get the SPIR-V intermediate code
    HOTFISH_PUBLIC std::vector<uint32_t> spirv() const;
};

inline ExecutableShaderStage ShaderStageDef::bind(const PipelineConfiguration& layout) const {
    return ExecutableShaderStage { *this, layout };
}

struct ShaderDefImpl;

/// @brief A shader definition (semi-compiled multi-stage shader with metadata)
class ShaderDef {
    friend class DefBuilder;
    std::unique_ptr<ShaderDefImpl> impl;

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

    HOTFISH_PUBLIC ShaderDef();
    /// @brief Copy constructor
    HOTFISH_PUBLIC ShaderDef(const ShaderDef& other);
    /// @brief Move constructor
    HOTFISH_PUBLIC ShaderDef(ShaderDef&& other);
    /// @brief Destructor
    HOTFISH_PUBLIC ~ShaderDef();

    /// @brief Generate DOT code to visualize the shader pipeline
    HOTFISH_PUBLIC std::string dotGraph() const;
};

template <typename... Args>
inline auto ShaderGraph::compile(Args&&... args) const 
    -> std::enable_if_t<(std::is_convertible_v<Args, NameDef> && ...), ShaderDef>
{
    auto arr = std::array<NameDef, sizeof...(Args)> { args... };
    auto va = VertexAttributes(arr.begin(), arr.end());
    return compile(va);
}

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

template <typename T>
inline AbstractShaderNode* TypedBinaryOperation<T>::copy(ShaderGraph* target) const {
    return target->add<TypedBinaryOperation<T>, const TypedBinaryOperation<T>&>(*this);
}

template <typename T>
inline AbstractShaderNode* TypedArrayLookup<T>::copy(ShaderGraph* target) const {
    return target->add<TypedArrayLookup<T>, const TypedArrayLookup<T>&>(*this);
}


/// @brief Tagging type for image URIs
class ImageUri : public std::string {};

} /** @brief glType of image references */
template<> inline GLSLType glType<shader::ImageUri>() { return { "int", {}}; }
namespace shader {

/// @brief Sample from a texture
class TextureSample : public AbstractShaderNode {
    friend class ShaderGraph;
    TextureSample(ShaderGraph* graph) : AbstractShaderNode(graph, "Texture Sample") {}
    TextureSample(ShaderGraph* graph, const TextureSample& other)
        : AbstractShaderNode(graph, other.name()),
          image(other.image),
          uv(other.uv),
          rgba(other.rgba) {}

   public:
    /// @brief URI identifying the image
    Input<ImageUri> image = { "image", binding("texture") };
    /// @brief UV coordinates to sample
    Input<Vec2f> uv = { "uv", binding("uv") };
    /// @brief Default color if no texture is set
    Input<RGBA> defaultColor = { "defaultColor", RGBA(1) };
    /// @brief The RGBA output
    Output<RGBA> rgba = { "rgba" };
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
inline Output<RGBA>* ShaderGraph::tex(std::string_view uri, UV uv) {
    auto tex = add<TextureSample>();
    tex->image = binding(uri); 
    if constexpr(!is_missing(uv)) tex->uv = uv;
    return &tex->rgba;
}

/// @brief Implements shading based on bidirectional scattering distribution functions (BSDF)
class PhysicallyBasedMaterial : public AbstractShaderNode {
    friend class ShaderGraph;
    PhysicallyBasedMaterial(ShaderGraph* graph) 
        : AbstractShaderNode(graph, "Physically Based Material") {}
    PhysicallyBasedMaterial(ShaderGraph* graph, const PhysicallyBasedMaterial& other)
        : AbstractShaderNode(graph, other.name()),
          baseColor(other.baseColor),
          metallic(other.metallic),
          roughness(other.roughness),
          IOR(other.IOR),
          alpha(other.alpha),
          normal(other.normal),
          color(other.color) {}

   public:
    /// @brief Material base color
    Input<RGB> baseColor = { "base color", RGB(0.5f, 0.5f, 0.5f) };
    /// @brief Material metallicity factor in range [0, 1]
    Input<float> metallic = { "metallic", 0.05f };
    /// @brief Material roughness in range [0, 1]
    Input<float> roughness = { "roughness", 0.5f };
    /// @brief Index of refraction
    Input<float> IOR = { "IOR", 1.5f };
    /// @brief Alpha channel for the computed color
    Input<float> alpha = { "alpha", 1.0f };
    /// @brief Surface normal
    Input<Vec3f> normal = { "normal", binding("normal") };
    /// @brief Output color
    Output<RGBA> color = { "color" };

    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<PhysicallyBasedMaterial, const PhysicallyBasedMaterial&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); };
};

template <typename BC, typename M, typename R, typename IOR, typename A, typename N>
inline Output<RGBA>* ShaderGraph::pbr(BC bc, M m, R r, IOR ior, A a, N n) {
    auto node = add<PhysicallyBasedMaterial>();
    if constexpr (!is_missing(bc))
        if constexpr(std::is_same_v<BC, RGB>)
            node->baseColor = bc;
        else
            node->baseColor = toRGB(bc);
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
    Input<TValue> in = { "in", TValue() };
    /// @brief Output from the previous stage
    Output<TValue> out = { "out" };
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

/// @brief Construct a vec4
class MakeVec4 : public AbstractShaderNode {
    friend class ShaderGraph;
    MakeVec4(ShaderGraph* graph) : AbstractShaderNode(graph, "Make Vec4") {}
    MakeVec4(ShaderGraph* graph, const MakeVec4& other)
        : AbstractShaderNode(graph, other.name()),
          x(other.x), y(other.y), z(other.z), w(other.w) {}
public:
    /// @brief The x coordinate
    Input<float> x = {"x", 0};
    /// @brief The y coordinate
    Input<float> y = {"y", 0};
    /// @brief The z coordinate
    Input<float> z = {"z", 0};
    /// @brief The w coordinate
    Input<float> w = {"w", 1};
    /// @brief The vec4 output
    Output<Vec4f> xyzw = { "xyzw" };
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<MakeVec4, const MakeVec4&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a vector into its components
class Vec4Split : public AbstractShaderNode {
    friend class ShaderGraph;
    Vec4Split(ShaderGraph* graph) : AbstractShaderNode(graph, "Vec4 Split") {}
    Vec4Split(ShaderGraph* graph, const Vec4Split& other)
        : AbstractShaderNode(graph, other.name()), xyzw(other.xyzw) {}

   public:
    /// @brief The first vector
    Input<Vec4f> xyzw = { "xyzw", Vec4f(1, 1, 1, 1) };
    /// @brief The x-component
    Output<float> x = {"x"};
    /// @brief The y-component
    Output<float> y = {"y"};
    /// @brief The z-component
    Output<float> z = {"z"};
    /// @brief The w-component
    Output<float> w = {"w"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<Vec4Split, const Vec4Split&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

inline Vec4Split* ShaderGraph::split(Output<Vec4f>* xyzw) {
    auto n = add<Vec4Split>();
    n->xyzw = xyzw;
    return n;
}

/// @brief Construct a vec3
class MakeVec3 : public AbstractShaderNode {
    friend class ShaderGraph;
    MakeVec3(ShaderGraph* graph) : AbstractShaderNode(graph, "Make Vec3") {}
    MakeVec3(ShaderGraph* graph, const MakeVec3& other)
        : AbstractShaderNode(graph, other.name()),
          x(other.x), y(other.y), z(other.z) {}
public:
    /// @brief The x coordinate
    Input<float> x = {"x", 0};
    /// @brief The y coordinate
    Input<float> y = {"y", 0};
    /// @brief The z coordinate
    Input<float> z = {"z", 0};
    /// @brief The vec3 output
    Output<Vec3f> xyz = { "xyz" };
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<MakeVec3, const MakeVec3&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a vector into its components
class Vec3Split : public AbstractShaderNode {
    friend class ShaderGraph;
    Vec3Split(ShaderGraph* graph) : AbstractShaderNode(graph, "Vec3 Split") {}
    Vec3Split(ShaderGraph* graph, const Vec3Split& other)
        : AbstractShaderNode(graph, other.name()), xyz(other.xyz) {}

   public:
    /// @brief The first vector
    Input<Vec3f> xyz = { "xyz", Vec3f(1, 1, 1) };
    /// @brief The x-component
    Output<float> x = {"x"};
    /// @brief The y-component
    Output<float> y = {"y"};
    /// @brief The z-component
    Output<float> z = {"z"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<Vec3Split, const Vec3Split&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

inline Vec3Split* ShaderGraph::split(Output<Vec3f>* xyz) {
    auto n = add<Vec3Split>();
    n->xyz = xyz;
    return n;
}

/// @brief Construct an RGBA color
class MakeRGBA : public AbstractShaderNode {
    friend class ShaderGraph;
    MakeRGBA(ShaderGraph* graph) : AbstractShaderNode(graph, "Make RGBA") {}
    MakeRGBA(ShaderGraph* graph, const MakeRGBA& other)
        : AbstractShaderNode(graph, other.name()), r(other.r), g(other.g), b(other.b), a(other.a) {}
public:
    /// @brief The red channel
    Input<float> r = {"r", 0};
    /// @brief The green channel
    Input<float> g = {"g", 0};
    /// @brief The blue channel
    Input<float> b = {"b", 0};
    /// @brief The alpha channel
    Input<float> a = {"a", 1};
    /// @brief The RGBA output
    Output<RGBA> rgba = {"rgba"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<MakeRGBA, const MakeRGBA&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a color into its components
class RGBASplit : public AbstractShaderNode {
    friend class ShaderGraph;
    RGBASplit(ShaderGraph* graph) : AbstractShaderNode(graph, "RGBA Split") {}
    RGBASplit(ShaderGraph* graph, const RGBASplit& other)
        : AbstractShaderNode(graph, other.name()), rgba(other.rgba) {}
public:
    /// @brief The first vector
    Input<RGBA> rgba = {"rgba", RGBA()};
    /// @brief The red channel
    Output<float> r = {"r"};
    /// @brief The green channel
    Output<float> g = {"g"};
    /// @brief The blue channel
    Output<float> b = {"b"};
    /// @brief The alpha channel
    Output<float> a = {"a"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<RGBASplit, const RGBASplit&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

inline RGBASplit* ShaderGraph::split(Output<RGBA>* rgba) {
    auto n = add<RGBASplit>();
    n->rgba = rgba;
    return n;
}

/// @brief Construct an RGB color
class MakeRGB : public AbstractShaderNode {
    friend class ShaderGraph;
    MakeRGB(ShaderGraph* graph) : AbstractShaderNode(graph, "Make RGB") {}
    MakeRGB(ShaderGraph* graph, const MakeRGB& other)
        : AbstractShaderNode(graph, other.name()), r(other.r), g(other.g), b(other.b) {}
public:
    /// @brief The red channel
    Input<float> r = {"r", 0};
    /// @brief The green channel
    Input<float> g = {"g", 0};
    /// @brief The blue channel
    Input<float> b = {"b", 0};
    /// @brief The RGB output
    Output<RGB> rgb = {"rgb"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<MakeRGB, const MakeRGB&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

inline Output<RGB>* ShaderGraph::makeRGB(Output<float>* r, Output<float>* g, Output<float>* b) {
    auto n = add<MakeRGB>();
    n->r = r;
    n->g = g;
    n->b = b;
    return &n->rgb;
}

inline Output<RGB>* ShaderGraph::toRGB(Output<RGBA>* rgba) {
    auto s = split(rgba);
    return makeRGB(&s->r, &s->g, &s->b);
}

/// @brief Split a color into its components
class RGBSplit : public AbstractShaderNode {
    friend class ShaderGraph;
    RGBSplit(ShaderGraph* graph) : AbstractShaderNode(graph, "RGB Split") {}
    RGBSplit(ShaderGraph* graph, const RGBSplit& other)
        : AbstractShaderNode(graph, other.name()), rgb(other.rgb) {}
public:
    /// @brief The input color
    Input<RGB> rgb = {"rgb", RGB()};
    /// @brief The red channel
    Output<float> r = {"r"};
    /// @brief The green channel
    Output<float> g = {"g"};
    /// @brief The blue channel
    Output<float> b = {"b"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<RGBSplit, const RGBSplit&>(*this);
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

inline RGBSplit* ShaderGraph::split(Output<RGB>* rgb) {
    auto n = add<RGBSplit>();
    n->rgb = rgb;
    return n;
}

/// @brief Shader node that converts local coordinates to world coordinates
///
/// This is equivalent to multiplying by the Model matrix
class LocalToWorld : public AbstractShaderNode {
    friend class ShaderGraph;
    LocalToWorld(ShaderGraph* graph) : AbstractShaderNode(graph, "Local to World") {}
    LocalToWorld(ShaderGraph* graph, const LocalToWorld& other)
        : AbstractShaderNode(graph, other.name()), local(other.local) {}
public:
    /// @brief Local coordinate
    Input<Vec3f> local = {"local", Vec3f(0, 0, 0)};
    /// @brief World coordinate
    Output<Vec3f> world = {"world"};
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
    VertexPosition(ShaderGraph* graph) : VertexOutput(graph, "Vertex Position") {}
    VertexPosition(ShaderGraph* graph, const VertexPosition& other) 
        : VertexOutput(graph, other.name()), position(other.position) { }

public:
    /// @brief Vertex position
    Input<Vec4f> position = {"position", Vec4f(0, 0, 0, 0)};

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
    FragmentColor(ShaderGraph* graph) : FragmentOutput(graph, "Fragment Color") {}
    FragmentColor(ShaderGraph* graph, const FragmentColor& other)
        : FragmentOutput(graph, other.name()), color(other.color) {}

public:
    /// @brief Fragment color
    Input<RGBA> color = {"color", RGBA()};

    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<FragmentColor, const FragmentColor&>(*this);
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

inline Output<RGBA>* ShaderGraph::frag(Output<RGBA>* color) {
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
    ParameterBinding(ShaderGraph* graph, std::string_view name)
        : BindingNode(graph, std::string("param:") + std::string(name)) { m_name = name; }
    ParameterBinding(ShaderGraph* graph, const ParameterBinding& other)
        : BindingNode(graph, other.name()) { m_name = other.m_name; }
public:
    /// @brief Value of the parameter
    Output<Value> value = {"value"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<ParameterBinding, const ParameterBinding&>(*this);
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return hotfish::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::MATERIAL; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
};

template <typename Value>
inline Output<Value>* ShaderGraph::param(std::string_view name) {
    return &add<ParameterBinding<Value>>(name)->value;
}

template <typename T, typename A, typename I>
inline Output<T>* ShaderGraph::lookup(A array, I index) {
    auto res = add<TypedArrayLookup<T>>();
    res->index = index;
    res->array = array;
    return &res->item;
}

/// @brief Binding to a vertex attribute
template <typename Value>
class VertexAttributeBinding : public BindingNode {
    friend class ShaderGraph;
    VertexAttributeBinding(ShaderGraph* graph, std::string_view name) 
        : BindingNode(graph, std::string("vertex:") + std::string(name)) { m_name = name; }
    VertexAttributeBinding(ShaderGraph* graph, const VertexAttributeBinding& other)
        : BindingNode(graph, other.name()) { m_name = other.m_name; }
public:
    /// @brief Value of the parameter
    Output<Value> value = {"value"};
    AbstractShaderNode* copy(ShaderGraph* target) const override {
        return target->add<VertexAttributeBinding, const VertexAttributeBinding&>(*this);
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return hotfish::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::VERTEX; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
};

template <typename T>
inline Output<T>* ShaderGraph::vertexAttr(std::string_view name) {
    return &add<VertexAttributeBinding<T>>(name)->value;
}

template <typename Value>
StageTransitionNode* Input<Value>::makeTransition() {
    using TransitionType = StageTransition<Value>;
    auto xn = node()->graph->template add<TransitionType>();
    node()->graph->sandwich(&xn->in, &xn->out, this);
    return xn;
}

} // namespace shader
} // namespace hotfish

#endif // INC_HOTFISH_SHADERGRAPH_HPP
