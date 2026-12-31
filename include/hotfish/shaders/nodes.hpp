// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Shader graph nodes for arithmetic, data access, and shader stages.

#ifndef INC_HOTFISH_SHADERS_NODES_HPP
#define INC_HOTFISH_SHADERS_NODES_HPP

#include <array>
#include <string>
#include <vector>
#include <hotfish/dynstruct.hpp>

namespace hotfish { class RayScene; }

namespace hotfish::shader {

//---------------------------------------- Enumerations -------------------------------------------

/// @brief Binary operator types for @ref hotfish::shader::BinaryOperation nodes
enum class BinaryOperator {
    multiply = '*',  ///< multiplication
    divide   = '/',  ///< division
    add      = '+',  ///< addition
    subtract = '-',  ///< subtraction
    pow      = '^',  ///< exponentiation
    min      = 'v',  ///< minimum
    max      = 'x',  ///< maximum
};

/// @brief Coordinate spaces for shader values and vertex attributes.
enum class VectorSpace {
    Nonvector, ///< Input is not a spatial vector.
    Object,    ///< Object-local space.
    World,     ///< World space.
    Tangent,   ///< Tangent space.
    UV,        ///< Texture coordinate space.
    View,      ///< Camera-relative view space.
    Clip,      ///< Homogeneous clip space.
    NDC        ///< Normalized device coordinates.
};

/// @brief How a value transforms between coordinate spaces.
enum class VectorTransform {
    Nontransforming, ///< Unchanged by coordinate transforms.
    Point,           ///< A point that includes translation.
    Vector,          ///< A vector transformed by the linear part of the matrix.
    Covector,        ///< A normal transformed by the inverse transpose.
    UV               ///< A texture coordinate.
};

/// @brief Built-in shader functions returning a scalar or a vector.
enum class Intrinsic {
    floor,      ///< Round down, componentwise.
    fract,      ///< Fractional part, componentwise.
    mod,        ///< Floor-based modulo, componentwise.
    clamp,      ///< Clamp each component to the given bounds.
    step,       ///< Return zero below an edge and one at or above it.
    smoothstep, ///< Cubic interpolation from zero to one between two edges.
    fwidth,     ///< Sum of absolute screen-space x and y derivatives.
    normalize,  ///< Scale a vector to unit length.
    cross,      ///< Cross product of two 3-vectors.
    reflect     ///< Reflect an incident vector about a unit normal.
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

//---------------------------------------- Visitor ------------------------------------------------

class AbstractShaderNode;
class AbstractInput;
class AbstractOutput;
class StageTransitionNode;
class ArrayLookup;
class BindingNode;
class ConstantValue;
class BinaryOperation;
class IntrinsicNode;
class DotProduct3;
class DotProduct4;
class TextureSample;
class NormalMap;
class BumpMap;
class PhysicallyBasedMaterial;
class Vec4Split;
class MakeVec4;
class Vec3Split;
class MakeVec3;
class Vec2Split;
class MakeVec2;
class RGBSplit;
class MakeRGB;
class MixRGB;
class HueSaturationValue;
class NoiseTexture;
class WaveTexture;
class ColorRamp;
class MapRange;
class MixShader;
class RGBASplit;
class MakeRGBA;
class LocalToWorld;
class CoordinateTransform;
class SurfacePosition;
class VertexPosition;
class HorizonPlane;
class CameraPosition;
class CameraRay;
class RayQuery;
class FragmentOp;
class ShaderBlock;
class FragmentColor;
class Skybox;
class BarycentricCoordinate;

/// @brief ABC for a shader node visitor
class AbstractShaderNodeVisitor {
public:
    /// @brief Visit a texture sample node
    virtual void visit(TextureSample* node) = 0;
    /// @brief Visit a normal map
    virtual void visit(NormalMap* node) = 0;
    /// @brief Visit a bump map
    virtual void visit(BumpMap* node) = 0;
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
    /// @brief Visit a vec2 split-to-components node
    virtual void visit(Vec2Split* node) = 0;
    /// @brief Visit a vec2 constructor node
    virtual void visit(MakeVec2* node) = 0;
    /// @brief Visit an RGB split-to-components node
    virtual void visit(RGBSplit* node) = 0;
    /// @brief Visit an RGB constructor node
    virtual void visit(MakeRGB* node) = 0;
    /// @brief Visit an RGB color mixing node
    virtual void visit(MixRGB* node) = 0;
    /// @brief Visit a fractal noise texture.
    virtual void visit(NoiseTexture*) { throw std::logic_error("shader visitor does not support noise textures"); }
    /// @brief Visit a wave texture.
    virtual void visit(WaveTexture*) { throw std::logic_error("shader visitor does not support wave textures"); }
    /// @brief Visit a color ramp.
    virtual void visit(ColorRamp*) { throw std::logic_error("shader visitor does not support color ramps"); }
    /// @brief Visit a range mapping.
    virtual void visit(MapRange*) { throw std::logic_error("shader visitor does not support range mapping"); }
    /// @brief Visit a mix of two shaded colors.
    virtual void visit(MixShader*) { throw std::logic_error("shader visitor does not support shader mixing"); }
    /// @brief Visit an RGBA split-to-components node
    virtual void visit(RGBASplit* node) = 0;
    /// @brief Visit an RGBA constructor node
    virtual void visit(MakeRGBA* node) = 0;
    /// @brief Visit a constant
    virtual void visit(ConstantValue* node) = 0;
    /// @brief Visit a binary operator
    virtual void visit(BinaryOperation* node) = 0;
    /// @brief Visit a built-in shader function.
    virtual void visit(IntrinsicNode*) { throw std::logic_error("shader visitor does not support intrinsics"); }
    /// @brief Visit a 3-vector dot product
    virtual void visit(DotProduct3* node) = 0;
    /// @brief Visit a 4-vector dot product
    virtual void visit(DotProduct4* node) = 0;
    /// @brief Visit an array lookup
    virtual void visit(ArrayLookup* node) = 0;
    /// @brief Visit a local-to-world transform
    virtual void visit(LocalToWorld* node) = 0;
    /// @brief Visit an explicit point, direction, or normal transform.
    virtual void visit(CoordinateTransform*) { throw std::logic_error("shader visitor does not support coordinate transforms"); }
    /// @brief Visit the shaded surface position.
    virtual void visit(SurfacePosition*) { throw std::logic_error("shader visitor does not support surface position"); }
    /// @brief Visit a gl_Position node
    virtual void visit(VertexPosition* node) = 0;
    /// @brief Visit the far horizon plane generator
    virtual void visit(HorizonPlane* node) = 0;
    /// @brief Visit the camera position generator
    virtual void visit(CameraPosition* node) = 0;
    /// @brief Visit the camera ray generator
    virtual void visit(CameraRay* node) = 0;
    /// Visit a fragment library operation or a light reduction.
    virtual void visit(FragmentOp*) { throw std::logic_error("shader visitor does not support fragment operations"); }
    /// Visit a structured fragment subgraph.
    virtual void visit(ShaderBlock*) { throw std::logic_error("shader visitor does not support subgraphs"); }
    /// @brief Visit an inline closest-hit or visibility query.
    virtual void visit(RayQuery*) { throw std::logic_error("shader visitor does not support ray queries"); }
    /// @brief Visit a gl_FragColor node
    virtual void visit(FragmentColor* node) = 0;
    /// @brief Visit a binding node
    virtual void visit(BindingNode* node) = 0;
    /// @brief Visit a skybox
    virtual void visit(Skybox* node) = 0;
    /// @brief Visit barycentric coordinate
    virtual void visit(BarycentricCoordinate* node) = 0;
    /// @brief Visit an HSV color adjustment.
    virtual void visit(HueSaturationValue*) { throw std::logic_error("shader visitor does not support HSV adjustment"); }
};

//---------------------------------------- Factory ------------------------------------------------

/// @brief A link from one node's output to another node's input
struct NodeLink {
    /// @brief The source (output value)
    AbstractOutput* source;
    /// @brief The target (input value)
    AbstractInput* target;
};

/// @brief Abstract base class for containers that own shader nodes
class AbstractNodeContainer {
public:
    virtual ~AbstractNodeContainer() = default;
    /// @brief Take ownership of a node and return a pointer to it
    /// @param node Node that will be transferred to the container
    /// @return A non-owning pointer to the node
    virtual AbstractShaderNode* add(std::unique_ptr<AbstractShaderNode>&& node) = 0;

    /// @brief Take ownership of a node and return a pointer to it
    /// @tparam Node Type of node
    /// @param node Node that will be transferred to the container
    /// @return A non-owning pointer to the node
    template <typename Node>
    Node* add(std::unique_ptr<Node>&& node) {
        std::unique_ptr<AbstractShaderNode> base = std::move(node);
        return dynamic_cast<Node*>(add(std::move(base)));
    }

    /// @brief Link an output to an input
    /// @param from Output from a node
    /// @param to Input to a node
    virtual void link(AbstractOutput* from, AbstractInput* to) = 0;

    /// @brief Sandwich a node (or nodes) between two linked nodes
    ///
    /// This will rewire `oldInput` to `newOutput`, and wire the output that
    /// currently connects to `oldInput` (if any such exists) to `newInput`.
    /// @param newInput Input to the inserted subgraph
    /// @param newOutput Output of the inserted subgraph
    /// @param oldInput Input before which the subgraph is inserted
    virtual void sandwich(AbstractInput* newInput, AbstractOutput* newOutput,
                          AbstractInput* oldInput) = 0;

    /// @brief Get an iterable for the nodes
    virtual poly_range<AbstractShaderNode*> nodes() const = 0;

    /// @brief Get an iterable for the links between node pins
    virtual poly_range<NodeLink&> links() const = 0;
};

//---------------------------------------- Node ABC -----------------------------------------------

/// @brief Abstract base class for inputs and outputs of nodes
class AbstractNodePin {
   public:
    /// @brief Get the name of this pin
    virtual std::string_view name() const = 0;
};

/// @brief Represents a binding for an @ref Input
class InputBinding {
    std::string nm;

public:
    /// Create an input binding with no explicit source.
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
    /// @brief Copy the default value into a @ref DynamicGLSLStruct
    /// @param s The structure to copy to
    /// @param index The member index at which to place the value
    virtual void copyDefaultValue(DynamicGLSLStruct& s, int index) = 0;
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
    AbstractNodeContainer* graph;
    /// @brief List of inputs
    std::vector<AbstractInput*> ins;
    /// @brief List of outputs
    std::vector<AbstractOutput*> outs;
    /// @brief Constructor for in-place construction within a container; called by a `NodeFactory`
    HOTFISH_PUBLIC AbstractShaderNode(AbstractNodeContainer* graph, std::string_view name);

public:
    AbstractShaderNode(const AbstractShaderNode& other) = delete;
    virtual ~AbstractShaderNode() {}
    /// @brief Get the name of this node
    const std::string& name() const { return nodeName; }
    /// @brief Set the name of this node
    /// @param newName The new name to set
    virtual void setName(std::string_view newName) { nodeName = newName; }
    AbstractNodeContainer* owner() const { return graph; }
    /// @brief The node's input pins
    const std::vector<AbstractInput*>& inputs() const { return ins; }
    /// @brief The node's output pins
    const std::vector<AbstractOutput*>& outputs() const { return outs; }
    /// @brief Copy this node to another graph (without links)
    virtual AbstractShaderNode* copy(AbstractNodeContainer* target) const = 0;
    /// @brief Which shader stages this node can be used in
    virtual NodeStageValidity stageValidity() const = 0;
    /// @brief Visitor pattern implementation
    virtual void receive(AbstractShaderNodeVisitor* visitor) = 0;
};

template <typename Value> struct OutputRef;

/// @brief Wrapper for shader node output properties
/// @tparam Value value type
template <typename Value>
class Output : public AbstractOutput {
    friend struct OutputRef<Value>;
    AbstractShaderNode* n;
    std::string pinName;
    inline AbstractNodeContainer* graph() { return n->graph; }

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
    std::vector<AbstractInput*> targets() override {
        std::vector<AbstractInput*> ins;
        for (auto& l : n->graph->links())
            if (l.source == this) ins.push_back(l.target);
        return ins;
    }
    bool isConnected() const override {
        for (auto& l : n->graph->links())
            if (l.source == this) return true;
        return false;
    }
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
    inline Output<Value>* operator = (Output<Value>* linkage) {
        n->graph->link(linkage, this);
        return linkage;
    }
    /// @brief Set this input's default value
    inline Value& operator = (const Value& value) { return this->value = value; }
    /// @brief Bind this input to a shader parameter or input
    inline InputBinding& operator=(const InputBinding& binding) { return this->bind = binding; }
    AbstractOutput* source() override {
        for (auto& l : n->graph->links())
            if (l.target == this) return l.source;
        return nullptr;
    }
    StageTransitionNode* makeTransition() override;
    void copyDefaultValue(DynamicGLSLStruct& s, int index) override {
        s.member<Value>(index) = value;
    }
};

/// @brief Intermediate class for tagging vertex shader outputs
class VertexOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    VertexOutput(AbstractNodeContainer* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
};

/// @brief Intermediate class for tagging fragment shader outputs
class FragmentOutput : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    FragmentOutput(AbstractNodeContainer* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
};

//---------------------------------------- Concrete Nodes -----------------------------------------


/// @brief Intermediate class for tagging nodes that transition between shaders
class StageTransitionNode : public AbstractShaderNode {
protected:
    /// @brief Pass-through constructor
    StageTransitionNode(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Stage Transition") {}
public:
    /// @brief ID that can be used to track the variable between stages
    std::string id = uniqueId();
    /// @brief The input of this transition
    virtual AbstractInput* input() = 0;
    /// @brief The output of this transition
    virtual AbstractOutput* output() = 0;
};

/// @brief Intermediate class for tagging nodes that bind to layouts
class BindingNode : public AbstractShaderNode {
protected:
    /// @brief Name to bind to
    std::string m_name;
    /// @brief Pass-through constructor
    BindingNode(AbstractNodeContainer* graph, std::string_view name) : AbstractShaderNode(graph, name) {}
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
    void receive(AbstractShaderNodeVisitor* visitor) override {
        return visitor->visit(this);
    }
};

/// @brief Binary operation
class BinaryOperation : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
protected:
    /// @brief Construct with a graph and operator type
    BinaryOperation(AbstractNodeContainer* graph, BinaryOperator op) 
        : AbstractShaderNode(graph, std::string(1, char(op))), op(op) {}
    /// @brief Construct with a graph and a reference operation to copy
    BinaryOperation(AbstractNodeContainer* graph, const BinaryOperation& other)
        : AbstractShaderNode(graph, other.name()), op(other.op) {}

public:
    /// @brief The operator to apply
    BinaryOperator op = BinaryOperator::add;
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    inline void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
    /// @brief Get the type of the operands
    virtual GLSLType operandsType() const = 0;
};

/// @brief A binary operation on a specific operand type
/// @tparam Operand The operand type
template <typename Operand>
class TypedBinaryOperation : public BinaryOperation {
    template<typename T> friend class NodeFactory;
    friend class OutputRef<Operand>;
    TypedBinaryOperation(AbstractNodeContainer* graph, BinaryOperator op)
        : BinaryOperation(graph, op) {}
    TypedBinaryOperation(AbstractNodeContainer* graph, const TypedBinaryOperation& other)
        : BinaryOperation(graph, other), in1(other.in1), in2(other.in2), out(other.out) {}
public:
    /// @brief The first input
    Input<Operand> in1 = {"in1", Operand()};
    /// @brief The second input
    Input<Operand> in2 = {"in2", Operand()};
    /// @brief the output
    Output<Operand> out = {"out"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<TypedBinaryOperation>(
            new TypedBinaryOperation(target, *this)));
    }
    /// @brief Gets the type of the operands
    GLSLType operandsType() const override { return glType<Operand>(); }
};

/// @brief A call to a built-in shader function.
class IntrinsicNode : public AbstractShaderNode {
public:
    /// Name and argument count of an intrinsic.
    struct Signature {
        std::string_view name; ///< Function name in the generated shader.
        std::size_t arity; ///< Argument count.
    };

    /// Look up the function name and argument count.
    static constexpr Signature signature(Intrinsic operation) {
        switch (operation) {
            case Intrinsic::floor: return {"floor", 1};
            case Intrinsic::fract: return {"fract", 1};
            case Intrinsic::mod: return {"mod", 2};
            case Intrinsic::clamp: return {"clamp", 3};
            case Intrinsic::step: return {"step", 2};
            case Intrinsic::smoothstep: return {"smoothstep", 3};
            case Intrinsic::fwidth: return {"fwidth", 1};
            case Intrinsic::normalize: return {"normalize", 1};
            case Intrinsic::cross: return {"cross", 2};
            case Intrinsic::reflect: return {"reflect", 2};
        }
        throw std::invalid_argument("unknown shader intrinsic");
    }

    /// The function emitted for this node.
    Intrinsic operation() const { return function; }

    NodeStageValidity stageValidity() const override {
        return function == Intrinsic::fwidth ? NodeStageValidity::FRAGMENT : NodeStageValidity::ALL;
    }

    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }

protected:
    /// Construct and validate an intrinsic overload.
    IntrinsicNode(AbstractNodeContainer* graph, Intrinsic function, std::size_t arity, GLSLType type)
        : AbstractShaderNode(graph, signature(function).name), function(function) {
        if (signature(function).arity != arity)
            throw std::invalid_argument("incorrect argument count for " + name());
        const auto base = type.baseType;
        const bool vector = base == "vec2" || base == "vec3" || base == "vec4";
        if (!type.arrayDims.empty() || (!vector && base != "float"))
            throw std::invalid_argument("shader intrinsic requires float or vector arguments: " + name());
        if (function == Intrinsic::cross && base != "vec3")
            throw std::invalid_argument("cross requires 3-vector arguments");
        if ((function == Intrinsic::reflect || function == Intrinsic::normalize) && !vector)
            throw std::invalid_argument(name() + " requires vector arguments");
    }

    /// Copy the intrinsic into a different graph.
    IntrinsicNode(AbstractNodeContainer* graph, const IntrinsicNode& other)
        : AbstractShaderNode(graph, other.name()), function(other.function) {}

private:
    Intrinsic function;
};

/// @brief An intrinsic whose arguments and result share a GLSL type.
template <typename Value, std::size_t Arity>
class TypedIntrinsic : public IntrinsicNode {
    template <typename T> friend class NodeFactory;

    template <std::size_t... Indices>
    static auto makeArguments(std::index_sequence<Indices...>) {
        constexpr std::array names{"x", "y", "z"};
        return std::array<Input<Value>, Arity>{Input<Value>(names[Indices], Value{})...};
    }

    static_assert(Arity >= 1 && Arity <= 3);

    TypedIntrinsic(AbstractNodeContainer* graph, Intrinsic function)
        : IntrinsicNode(graph, function, Arity, glType<Value>()), arguments(makeArguments(std::make_index_sequence<Arity>{})) {}

    TypedIntrinsic(AbstractNodeContainer* graph, const TypedIntrinsic& other)
        : IntrinsicNode(graph, other), arguments(other.arguments), result(other.result) {}

public:
    std::array<Input<Value>, Arity> arguments; ///< Function arguments in GLSL order.
    Output<Value> result = {"result"}; ///< Value returned by the function.

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<TypedIntrinsic>(new TypedIntrinsic(target, *this)));
    }
};

/// @brief Constant value
class ConstantValue : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
protected:
    /// @brief Construct with a graph and operator type
    ConstantValue(AbstractNodeContainer* graph, std::string_view name)
        : AbstractShaderNode(graph, name) {}
    /// @brief Construct with a graph and a reference operation to copy
    ConstantValue(AbstractNodeContainer* graph, const ConstantValue& other)
        : AbstractShaderNode(graph, other.name()) {}

public:
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    inline void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
    /// @brief Get the type of the value
    virtual GLSLType valueType() const = 0;
};

/// @brief A constant value of a specific type
/// @tparam Value Value type
template <typename Value>
class TypedConstantValue : public ConstantValue {
    template<typename T> friend class NodeFactory;
    friend class OutputRef<Value>;
    TypedConstantValue(AbstractNodeContainer* graph, Value x) : ConstantValue(graph, std::to_string(x)), constant(x) {}
    TypedConstantValue(AbstractNodeContainer* graph, const TypedConstantValue& other)
        : ConstantValue(graph, other), constant(other.constant), value(other.value) {}

public:
    /// @brief the constant
    Value constant;
    /// @brief the output value
    Output<Value> value = {"value"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<TypedConstantValue>(new TypedConstantValue(target, *this)));
    }
    /// @brief Gets the type of the value
    GLSLType valueType() const override { return glType<Value>(); }
};

/// @brief A dot product between 3-vectors
class DotProduct3 : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    friend class OutputRef<Vec3f>;
    DotProduct3(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "dot") {}
    DotProduct3(AbstractNodeContainer* graph, const DotProduct3& other)
        : AbstractShaderNode(graph, other.name()), v1(other.v1), v2(other.v2), dot(other.dot) {}

public:
    /// @brief The first input
    Input<Vec3f> v1 = {"v1", Vec3f()};
    /// @brief The second input
    Input<Vec3f> v2 = {"v2", Vec3f()};
    /// @brief the output
    Output<float> dot = {"dot"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<DotProduct3>(new DotProduct3(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    inline void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief A dot product between 4-vectors
class DotProduct4 : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    friend class OutputRef<Vec3f>;
    DotProduct4(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "dot") {}
    DotProduct4(AbstractNodeContainer* graph, const DotProduct4& other)
        : AbstractShaderNode(graph, other.name()), v1(other.v1), v2(other.v2), dot(other.dot) {}

public:
    /// @brief The first input
    Input<Vec4f> v1 = {"v1", Vec4f()};
    /// @brief The second input
    Input<Vec4f> v2 = {"v2", Vec4f()};
    /// @brief the output
    Output<float> dot = {"dot"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<DotProduct4>(new DotProduct4(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    inline void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief An array lookup (indexing) operation
class ArrayLookup : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
protected:
    /// @brief Construct with a graph
    ArrayLookup(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Array Lookup") {}
    /// @brief Construct with a graph and a reference operation to copy
    ArrayLookup(AbstractNodeContainer* graph, const ArrayLookup& other)
        : AbstractShaderNode(graph, other.name()) {}

public:
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    inline void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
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

} namespace hotfish {
/** @brief glType of array references */
template<> inline GLSLType glType<shader::ArrayRef>() { return { "_array", {}}; }
} namespace hotfish::shader {


/// @brief Lookup (index) into a typed array
/// @tparam T Type of elements in the array
template <typename T>
class TypedArrayLookup : public ArrayLookup {
    template<typename U> friend class NodeFactory;
    TypedArrayLookup(AbstractNodeContainer* graph) : ArrayLookup(graph) {}
    TypedArrayLookup(AbstractNodeContainer* graph, const TypedArrayLookup& other)
        : ArrayLookup(graph, other), array(other.array), index(other.index) {}
public:
    /// @brief The array to index
    Input<ArrayRef> array = {"array", ArrayRef {}};
    /// @brief The index into the array
    Input<int> index = {"index", 0};
    /// @brief The item in `array` at position `index`
    Output<T> item = {"item"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<TypedArrayLookup>(
            new TypedArrayLookup(target, *this)));
    }
protected:
    AbstractInput& getArray() override { return array; }
    AbstractInput& getIndex() override { return index; }
    AbstractOutput& getResult() override { return item; }
};

/// @brief Tagging type for image URIs
class ImageUri : public std::string {};

} namespace hotfish {
/** @brief glType of image references */
template<> inline GLSLType glType<shader::ImageUri>() { return { "int", {}}; }
} namespace hotfish::shader {

/// @brief Sample from a texture
class TextureSample : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    TextureSample(AbstractNodeContainer* graph, bool vertexSample = false)
        : AbstractShaderNode(graph, "Texture Sample"), vertexSample(vertexSample) {}
    TextureSample(AbstractNodeContainer* graph, const TextureSample& other)
        : AbstractShaderNode(graph, other.name()),
          vertexSample(other.vertexSample),
          image(other.image),
          uv(other.uv),
          defaultColor(other.defaultColor),
          rgba(other.rgba) {}
    const bool vertexSample;

public:
    /// @brief URI identifying the image
    Input<ImageUri> image = { "image", binding("texture") };
    /// @brief UV coordinates to sample
    Input<Vec2f> uv = { "uv", binding("texcoord") };
    /// @brief Default color if no texture is set
    Input<RGBA> defaultColor = { "defaultColor", RGBA(1) };
    /// @brief The RGBA output
    Output<RGBA> rgba = { "rgba" };
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<TextureSample>(
            new TextureSample(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return vertexSample ? NodeStageValidity::VERTEX : NodeStageValidity::FRAGMENT;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Normal mapping node
class NormalMap : public AbstractShaderNode {
    template <typename T>
    friend class NodeFactory;
    NormalMap(AbstractNodeContainer* graph)
        : AbstractShaderNode(graph, "Normal Map") {}
    NormalMap(AbstractNodeContainer* graph, const NormalMap& other)
        : AbstractShaderNode(graph, other.name()),
          rgb(other.rgb),
          normal(other.normal),
          tangent(other.tangent),
          signedTangent(other.signedTangent),
          uv(other.uv),
          strength(other.strength),
          convention(other.convention) {}
public:
    /// @brief RGB channel input
    Input<RGB> rgb = {"rgb", RGB(0.5f, 0.5f, 1.0f)};
    /// @brief Input normal
    Input<Vec3f> normal = {"normal", binding("normal")};
    /// @brief Input tangent
    Input<Vec3f> tangent = {"tangent", binding("tangent")};
    /// Optional object-space tangent and handedness for tangent-space normal textures.
    Input<Vec4f> signedTangent = {"signed tangent", Vec4f{}};
    /// With a UV source, scale the decoded XY components and derive missing tangents from UV gradients.
    Input<Vec2f> uv = {"uv", Vec2f{}};
    /// @brief Strength of the applied map
    Input<float> strength = {"strength", 1.0f};
    /// Blender blends Z from 1 at low strengths and optionally inverts the green channel.
    /// Standard uses XY scaling with UVs, or the original world-space tangent blend without UVs.
    enum class Convention { Standard, BlenderOpenGL, BlenderDirectX };
    /// Tangent-space decoding and strength convention.
    Convention convention = Convention::Standard;
    /// @brief Output normal
    Output<Vec3f> mappedNormal = {"mappedNormal"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(
            std::unique_ptr<NormalMap>(new NormalMap(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::FRAGMENT;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Bump mapping node
class BumpMap : public AbstractShaderNode {
    template <typename T>
    friend class NodeFactory;
    BumpMap(AbstractNodeContainer* graph)
        : AbstractShaderNode(graph, "Bump Map") {}
    BumpMap(AbstractNodeContainer* graph, const BumpMap& other)
        : AbstractShaderNode(graph, other.name()),
          height(other.height),
          normal(other.normal),
          tangent(other.tangent),
          strength(other.strength),
          distance(other.distance) {}
public:
    /// @brief Heightfield
    Input<float> height = {"height", 0.0f};
    /// @brief Input normal
    Input<Vec3f> normal = {"normal", binding("normal")};
    /// @brief Input tangent
    Input<Vec3f> tangent = {"tangent", binding("tangent")};
    /// @brief Strength of the applied map
    Input<float> strength = {"strength", 1.0f};
    /// @brief Distance to bump the normals
    Input<float> distance = {"distance", 1.0f};
    /// @brief Output normal
    Output<Vec3f> bumpedNormal = {"bumpedNormal"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(
            std::unique_ptr<BumpMap>(new BumpMap(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::FRAGMENT;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Implements shading based on bidirectional scattering distribution functions (BSDF)
class PhysicallyBasedMaterial : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    PhysicallyBasedMaterial(AbstractNodeContainer* graph)
        : AbstractShaderNode(graph, "Physically Based Material") {}
    PhysicallyBasedMaterial(AbstractNodeContainer* graph,
                            const PhysicallyBasedMaterial& other)
        : AbstractShaderNode(graph, other.name()),
          baseColor(other.baseColor),
          metallic(other.metallic),
          roughness(other.roughness),
          IOR(other.IOR),
          alpha(other.alpha),
          normal(other.normal),
          emission(other.emission),
          occlusion(other.occlusion),
          lighting(other.lighting),
          facing(other.facing),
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
    /// @brief Light the surface emits, added to the reflected light
    Input<RGB> emission = { "emission", RGB(0, 0, 0) };
    /// Ambient visibility applied to indirect diffuse lighting.
    Input<float> occlusion = {"occlusion", 1.f};
    /// Expanded lighting graph. Unconnected for the default metallic-roughness model until compilation.
    Input<Vec3f> lighting = {"lighting", Vec3f(0)};
    /// Keep the input normal, discard back faces, or reverse the back-face shading normal.
    enum class Facing { AsSupplied, FrontOnly, TwoSided };
    Facing facing = Facing::AsSupplied;
    /// @brief Output color
    Output<RGBA> color = { "color" };

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<PhysicallyBasedMaterial>(
            new PhysicallyBasedMaterial(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); };
};

/// @brief Node representing a transition between shader stages
/// @tparam TValue Type of value being passed between stages
template <typename TValue>
class StageTransition : public StageTransitionNode {
    template<typename T> friend class NodeFactory;
    friend class Input<TValue>;
    StageTransition(AbstractNodeContainer* graph)
        : StageTransitionNode(graph) {}
    StageTransition(AbstractNodeContainer* graph, const StageTransition& other)
        : StageTransitionNode(graph), in(other.in) {}

public:
    /// @brief Input to the next stage
    Input<TValue> in = { "in", TValue() };
    /// @brief Output from the previous stage
    Output<TValue> out = { "out" };
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<StageTransition>(
            new StageTransition(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this, glType<TValue>());
    };
    AbstractInput* input() override { return &in; }
    AbstractOutput* output() override { return &out; }
};

template <typename Value>
inline StageTransitionNode* Input<Value>::makeTransition() {
    using TransitionType = StageTransition<Value>;
    auto xn = node()->graph->add(std::unique_ptr<TransitionType>(
        new TransitionType(node()->graph)
    ));
    node()->graph->sandwich(&xn->in, &xn->out, this);
    return xn;
}

/// @brief Construct a vec4
class MakeVec4 : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MakeVec4(AbstractNodeContainer* graph)
        : AbstractShaderNode(graph, "Make Vec4") {}
    MakeVec4(AbstractNodeContainer* graph, const MakeVec4& other)
        : AbstractShaderNode(graph, other.name()),
          x(other.x),
          y(other.y),
          z(other.z),
          w(other.w) {}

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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MakeVec4>(
            new MakeVec4(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a vector into its components
class Vec4Split : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    Vec4Split(AbstractNodeContainer* graph)
        : AbstractShaderNode(graph, "Vec4 Split") {}
    Vec4Split(AbstractNodeContainer* graph, const Vec4Split& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<Vec4Split>(
            new Vec4Split(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Construct a vec3
class MakeVec3 : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MakeVec3(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Make Vec3") {}
    MakeVec3(AbstractNodeContainer* graph, const MakeVec3& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MakeVec3>(
            new MakeVec3(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a vector into its components
class Vec3Split : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    Vec3Split(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Vec3 Split") {}
    Vec3Split(AbstractNodeContainer* graph, const Vec3Split& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<Vec3Split>(
            new Vec3Split(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Construct a vec2
class MakeVec2 : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MakeVec2(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Make Vec2") {}
    MakeVec2(AbstractNodeContainer* graph, const MakeVec2& other)
        : AbstractShaderNode(graph, other.name()),
          x(other.x), y(other.y) {}
public:
    /// @brief The x coordinate
    Input<float> x = {"x", 0};
    /// @brief The y coordinate
    Input<float> y = {"y", 0};
    /// @brief The vec2 output
    Output<Vec2f> xy = { "xy" };
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MakeVec2>(
            new MakeVec2(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a vector into its components
class Vec2Split : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    Vec2Split(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Vec2 Split") {}
    Vec2Split(AbstractNodeContainer* graph, const Vec2Split& other)
        : AbstractShaderNode(graph, other.name()), xy(other.xy) {}

   public:
    /// @brief The first vector
    Input<Vec2f> xy = { "xyz", Vec2f(1, 1) };
    /// @brief The x-component
    Output<float> x = {"x"};
    /// @brief The y-component
    Output<float> y = {"y"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<Vec2Split>(
            new Vec2Split(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Construct an RGBA color
class MakeRGBA : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MakeRGBA(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Make RGBA") {}
    MakeRGBA(AbstractNodeContainer* graph, const MakeRGBA& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MakeRGBA>(
            new MakeRGBA(target, *this)));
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
    template<typename T> friend class NodeFactory;
    RGBASplit(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "RGBA Split") {}
    RGBASplit(AbstractNodeContainer* graph, const RGBASplit& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<RGBASplit>(
            new RGBASplit(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Construct an RGB color
class MakeRGB : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MakeRGB(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Make RGB") {}
    MakeRGB(AbstractNodeContainer* graph, const MakeRGB& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MakeRGB>(
            new MakeRGB(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Split a color into its components
class RGBSplit : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    RGBSplit(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "RGB Split") {}
    RGBSplit(AbstractNodeContainer* graph, const RGBSplit& other)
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
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<RGBSplit>(
            new RGBSplit(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Mix two RGB colors
class MixRGB : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    MixRGB(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Mix RGB") {}
    MixRGB(AbstractNodeContainer* graph, const MixRGB& other)
        : AbstractShaderNode(graph, other.name()),
          rgb1(other.rgb1),
          rgb2(other.rgb2),
          factor(other.factor) {}
public:
    /// @brief The red channel
    Input<RGB> rgb1 = {"rgb1", RGB(1)};
    /// @brief The green channel
    Input<RGB> rgb2 = {"rgb2", RGB(1)};
    /// @brief The mixing factor
    Input<float> factor = {"factor", 0};
    /// @brief The RGB output
    Output<RGB> rgb = {"rgb"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MixRGB>(new MixRGB(target, *this)));
    }
    NodeStageValidity stageValidity() const override {
        return NodeStageValidity::ALL;
    }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// Adjust the hue, saturation and value of a linear RGB color as in Blender.
class HueSaturationValue : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    HueSaturationValue(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Hue/Saturation/Value") {}
    HueSaturationValue(AbstractNodeContainer* graph, const HueSaturationValue& other)
        : AbstractShaderNode(graph, other.name()), color(other.color), hue(other.hue), saturation(other.saturation),
          value(other.value), factor(other.factor) {}
public:
    Input<RGB> color = {"color", RGB(0.8f)};
    Input<float> hue = {"hue", 0.5f};
    Input<float> saturation = {"saturation", 1.0f};
    Input<float> value = {"value", 1.0f};
    Input<float> factor = {"factor", 1.0f};
    Output<RGB> result = {"result"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<HueSaturationValue>(new HueSaturationValue(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Fractal Perlin noise over 3D coordinates, as Blender's Noise Texture computes it in fBM mode.
///
/// The factor sums octaves of signed Perlin noise, each `lacunarity` times finer and `roughness` times
/// weaker than the last. Normalized noise is remapped to about [0, 1]. The color is the factor and two
/// more noise values sampled at offset coordinates.
class NoiseTexture : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    NoiseTexture(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Noise Texture") {}
    NoiseTexture(AbstractNodeContainer* graph, const NoiseTexture& other)
        : AbstractShaderNode(graph, other.name()), vector(other.vector), scale(other.scale),
          detail(other.detail), roughness(other.roughness), lacunarity(other.lacunarity),
          distortion(other.distortion), normalized(other.normalized) {}

public:
    /// @brief Coordinates to sample; the default is the shaded position
    Input<Vec3f> vector = {"vector", binding("position")};
    /// @brief Coordinate scale
    Input<float> scale = {"scale", 5.0f};
    /// @brief Octaves beyond the first, from 0 to 15; a fraction blends in a partial octave
    Input<float> detail = {"detail", 2.0f};
    /// @brief Amplitude ratio between successive octaves
    Input<float> roughness = {"roughness", 0.5f};
    /// @brief Frequency ratio between successive octaves
    Input<float> lacunarity = {"lacunarity", 2.0f};
    /// @brief Amount of noise that warps the coordinates before sampling
    Input<float> distortion = {"distortion", 0.0f};
    /// @brief Remap the sum to about [0, 1] instead of leaving it signed
    bool normalized = true;
    /// @brief Noise value
    Output<float> fac = {"fac"};
    /// @brief The noise value and two decorrelated noise values
    Output<RGB> color = {"color"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<NoiseTexture>(new NoiseTexture(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Bands or rings of a periodic profile, as Blender's Wave Texture computes them.
class WaveTexture : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    WaveTexture(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Wave Texture") {}
    WaveTexture(AbstractNodeContainer* graph, const WaveTexture& other)
        : AbstractShaderNode(graph, other.name()), vector(other.vector), scale(other.scale),
          distortion(other.distortion), detail(other.detail), detailScale(other.detailScale),
          detailRoughness(other.detailRoughness), phase(other.phase), type(other.type),
          direction(other.direction), profile(other.profile) {}

public:
    /// @brief Whether the waves run along an axis or around one
    enum class Type { Bands, Rings };
    /// @brief The axis of the waves; `All` gives diagonal bands or spherical rings
    enum class Direction { X, Y, Z, All };
    /// @brief The shape of one wave
    enum class Profile { Sine, Saw, Triangle };

    /// @brief Coordinates to sample; the default is the shaded position
    Input<Vec3f> vector = {"vector", binding("position")};
    /// @brief Coordinate scale
    Input<float> scale = {"scale", 5.0f};
    /// @brief Amount of fractal noise added to the wave phase
    Input<float> distortion = {"distortion", 0.0f};
    /// @brief Octaves of the distortion noise beyond the first
    Input<float> detail = {"detail", 2.0f};
    /// @brief Coordinate scale of the distortion noise
    Input<float> detailScale = {"detailScale", 1.0f};
    /// @brief Amplitude ratio between octaves of the distortion noise
    Input<float> detailRoughness = {"detailRoughness", 0.5f};
    /// @brief Phase offset, in radians
    Input<float> phase = {"phase", 0.0f};
    /// @brief Bands or rings
    Type type = Type::Bands;
    /// @brief Axis of the bands or rings
    Direction direction = Direction::X;
    /// @brief Wave shape
    Profile profile = Profile::Sine;
    /// @brief Wave value in [0, 1]
    Output<float> fac = {"fac"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<WaveTexture>(new WaveTexture(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Map a factor to a color by interpolating between color stops.
///
/// Factors below the first stop take its color, and factors above the last stop take the last
/// color. With no stops the color is transparent black.
class ColorRamp : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    ColorRamp(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Color Ramp") {}
    ColorRamp(AbstractNodeContainer* graph, const ColorRamp& other)
        : AbstractShaderNode(graph, other.name()), factor(other.factor), stops(other.stops),
          interpolation(other.interpolation) {}

public:
    /// @brief A color at a position along the ramp
    struct Stop {
        float position; ///< Factor at which the color applies
        RGBA color;     ///< Linear color and alpha
    };
    /// @brief How the color changes between stops
    enum class Interpolation {
        Linear,  ///< Linear blend
        Ease,    ///< Smoothstep blend
        Constant ///< The color of the stop at or below the factor
    };

    /// @brief Position along the ramp
    Input<float> factor = {"factor", 0.5f};
    /// @brief Color stops in order of position
    std::vector<Stop> stops;
    /// @brief Blend between stops
    Interpolation interpolation = Interpolation::Linear;
    /// @brief Color at the factor
    Output<RGB> color = {"color"};
    /// @brief Alpha at the factor
    Output<float> alpha = {"alpha"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<ColorRamp>(new ColorRamp(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Remap a value from one range to another, as Blender's Map Range node does.
///
/// An empty source range gives zero.
class MapRange : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    MapRange(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Map Range") {}
    MapRange(AbstractNodeContainer* graph, const MapRange& other)
        : AbstractShaderNode(graph, other.name()), value(other.value), fromMin(other.fromMin),
          fromMax(other.fromMax), toMin(other.toMin), toMax(other.toMax), steps(other.steps),
          interpolation(other.interpolation), clampResult(other.clampResult) {}

public:
    /// @brief How the value moves through the target range
    enum class Interpolation {
        Linear,      ///< Proportionally
        Stepped,     ///< In `steps` equal steps
        Smoothstep,  ///< Along a cubic ease, clamped to the range
        Smootherstep ///< Along a quintic ease, clamped to the range
    };

    /// @brief Value to remap
    Input<float> value = {"value", 1.0f};
    /// @brief Start of the source range
    Input<float> fromMin = {"fromMin", 0.0f};
    /// @brief End of the source range
    Input<float> fromMax = {"fromMax", 1.0f};
    /// @brief Start of the target range
    Input<float> toMin = {"toMin", 0.0f};
    /// @brief End of the target range
    Input<float> toMax = {"toMax", 1.0f};
    /// @brief Number of steps for stepped interpolation
    Input<float> steps = {"steps", 4.0f};
    /// @brief Interpolation mode
    Interpolation interpolation = Interpolation::Linear;
    /// @brief Clamp linear and stepped results to the target range
    bool clampResult = true;
    /// @brief The remapped value
    Output<float> result = {"result"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MapRange>(new MapRange(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Blend two shaded colors, as Blender's Mix Shader node blends two shaders.
///
/// Coverage blends by the factor, and color blends in proportion to each input's coverage, so a
/// fully transparent input thins the other without darkening it.
class MixShader : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    MixShader(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Mix Shader") {}
    MixShader(AbstractNodeContainer* graph, const MixShader& other)
        : AbstractShaderNode(graph, other.name()), shader1(other.shader1), shader2(other.shader2),
          factor(other.factor) {}

public:
    /// @brief Shaded color at factor 0
    Input<RGBA> shader1 = {"shader1", RGBA(0, 0, 0, 1)};
    /// @brief Shaded color at factor 1
    Input<RGBA> shader2 = {"shader2", RGBA(0, 0, 0, 1)};
    /// @brief Blend factor, clamped to [0, 1]
    Input<float> factor = {"factor", 0.5f};
    /// @brief The blended color
    Output<RGBA> rgba = {"rgba"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<MixShader>(new MixShader(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Transform a local normal to world space using the inverse transpose.
class LocalToWorld : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    LocalToWorld(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Local to World") {}
    LocalToWorld(AbstractNodeContainer* graph, const LocalToWorld& other)
        : AbstractShaderNode(graph, other.name()), local(other.local), world(other.world) {}
public:
    /// @brief Local coordinate
    Input<Vec3f> local = {"local", Vec3f(0, 0, 0)};
    /// @brief World coordinate
    Output<Vec3f> world = {"world"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<LocalToWorld>(
            new LocalToWorld(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT | NodeStageValidity::VERTEX; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    }
};

/// @brief Transform a 3D point, direction, or normal between object, world, and view space.
class CoordinateTransform : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;

    CoordinateTransform(AbstractNodeContainer* graph, VectorSpace source, VectorSpace target, VectorTransform kind)
        : AbstractShaderNode(graph, "Coordinate Transform"), from(source), to(target), transform(kind) {
        const auto supported = [](VectorSpace space) {
            return space == VectorSpace::Object || space == VectorSpace::World || space == VectorSpace::View;
        };
        if (!supported(source) || !supported(target))
            throw std::invalid_argument("coordinate transforms support object, world, and view space");
        if (kind != VectorTransform::Point && kind != VectorTransform::Vector && kind != VectorTransform::Covector)
            throw std::invalid_argument("coordinate transforms require a point, direction, or normal");
    }

    CoordinateTransform(AbstractNodeContainer* graph, const CoordinateTransform& other)
        : AbstractShaderNode(graph, other.name()), from(other.from), to(other.to), transform(other.transform),
          value(other.value), result(other.result) {}

public:
    const VectorSpace from; ///< Space of the input.
    const VectorSpace to; ///< Space of the result.
    const VectorTransform transform; ///< How to transform the input.
    Input<Vec3f> value = {"value", Vec3f{}}; ///< Coordinate to transform.
    Output<Vec3f> result = {"result"}; ///< Transformed coordinate.

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<CoordinateTransform>(new CoordinateTransform(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX | NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief The shaded surface position in world or view space after vertex displacement.
class SurfacePosition : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;

    SurfacePosition(AbstractNodeContainer* graph, VectorSpace space)
        : AbstractShaderNode(graph, space == VectorSpace::World ? "World Position" : "View Position"), space(space) {
        if (space != VectorSpace::World && space != VectorSpace::View)
            throw std::invalid_argument("surface position supports world or view space");
    }

    SurfacePosition(AbstractNodeContainer* graph, const SurfacePosition& other)
        : AbstractShaderNode(graph, other.name()), space(other.space), position(other.position) {}

public:
    const VectorSpace space; ///< Space of the position.
    Output<Vec3f> position = {"position"}; ///< Interpolated surface position.

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<SurfacePosition>(new SurfacePosition(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Terminal node representing the vertex position output from the vertex
/// shader
class VertexPosition : public VertexOutput {
    template<typename T> friend class NodeFactory;
    VertexPosition(AbstractNodeContainer* graph) : VertexOutput(graph, "Vertex Position") {}
    VertexPosition(AbstractNodeContainer* graph, const VertexPosition& other) 
        : VertexOutput(graph, other.name()), position(other.position) { }

public:
    /// @brief Vertex position
    Input<Vec4f> position = {"position", Vec4f(0, 0, 0, 0)};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<VertexPosition>(
            new VertexPosition(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Terminal node representing vertex positions that generate the far horizon plane
class HorizonPlane : public VertexOutput {
    template<typename T> friend class NodeFactory;
    HorizonPlane(AbstractNodeContainer* graph) : VertexOutput(graph, "Horizon Plane") {}
    HorizonPlane(AbstractNodeContainer* graph, const HorizonPlane& other)
        : VertexOutput(graph, other.name()) {}

public:
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<HorizonPlane>(
            new HorizonPlane(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Node that outputs the position of the camera in world space
class CameraPosition : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    CameraPosition(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Camera Position") {}
    CameraPosition(AbstractNodeContainer* graph, const CameraPosition& other)
        : AbstractShaderNode(graph, other.name()), position(other.position) {}

public:
    /// @brief Camera position
    Output<Vec3f> position = {"position"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<CameraPosition>(
            new CameraPosition(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Node that outputs the normalized direction from the camera to the vertex position
class CameraRay : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    CameraRay(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Camera Ray") {}
    CameraRay(AbstractNodeContainer* graph, const CameraRay& other)
        : AbstractShaderNode(graph, other.name()), ray(other.ray) {}

public:
    /// @brief Camera ray
    Output<Vec3f> ray = {"ray"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<CameraRay>(
            new CameraRay(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// A closest hit, or a visibility test from origin to a target point.
class RayQuery : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    RayQuery(AbstractNodeContainer* graph, std::shared_ptr<RayScene> scene, bool segment, uint8_t mask)
        : AbstractShaderNode(graph, segment ? "Visibility" : "Ray Query"),
          scene(std::move(scene)), segment(segment), mask(mask) {}
    RayQuery(AbstractNodeContainer* graph, const RayQuery& other)
        : AbstractShaderNode(graph, other.name()), scene(other.scene), segment(other.segment), mask(other.mask),
          origin(other.origin), direction(other.direction), tMin(other.tMin), tMax(other.tMax),
          position(other.position), normal(other.normal), shadingNormal(other.shadingNormal),
          barycentric(other.barycentric), distance(other.distance),
          material(other.material), instance(other.instance), primitive(other.primitive), frontFacing(other.frontFacing),
          hit(other.hit) {}
public:
    std::shared_ptr<RayScene> scene;
    bool segment;
    uint8_t mask;
    Input<Vec3f> origin{"origin", Vec3f(0)}, direction{"direction", Vec3f(0,0,1)};
    Input<float> tMin{"tMin", .0001f}, tMax{"tMax", 1e30f};
    Output<Vec3f> position{"position"}, normal{"normal"}, shadingNormal{"shadingNormal"}, barycentric{"barycentric"};
    Output<float> distance{"distance"}, material{"material"}, instance{"instance"}, primitive{"primitive"},
                  frontFacing{"frontFacing"}, hit{"hit"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<RayQuery>(new RayQuery(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Terminal node representing color output from the fragment shader
class FragmentColor : public FragmentOutput {
    template<typename T> friend class NodeFactory;
    FragmentColor(AbstractNodeContainer* graph) : FragmentOutput(graph, "Fragment Color") {}
    FragmentColor(AbstractNodeContainer* graph, const FragmentColor& other)
        : FragmentOutput(graph, other.name()), color(other.color),
          coverage(other.coverage), alphaCutoff(other.alphaCutoff), maskCutoff(other.maskCutoff) {}

public:
    /// @brief Fragment color
    Input<RGBA> color = {"color", RGBA()};
    /// @brief How alpha controls coverage before a fragment writes color and depth.
    ///
    /// `Solid` ignores alpha, `Clip` discards fragments at or below @ref alphaCutoff, and `Dithered`
    /// discards them in a screen-space pattern whose density follows alpha. `Blended` keeps alpha and
    /// blends the color over what is behind it: a render graph draws such techniques after every solid
    /// draw, in a translucent subpass of their own, testing depth without writing it.
    enum class Coverage { Solid, Clip, Dithered, Blended };
    Coverage coverage = Coverage::Solid;
    /// @brief Minimum alpha for a fragment when using clipped coverage.
    float alphaCutoff = 0.5f;
    /// A connected mask threshold accepts equality, as required by glTF MASK.
    Input<float> maskCutoff = {"mask cutoff", .5f};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<FragmentColor>(
            new FragmentColor(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Skybox rendering
class Skybox : public AbstractShaderNode {
    template<typename T> friend class NodeFactory;
    Skybox(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Skybox") {}
    Skybox(AbstractNodeContainer* graph, const Skybox& other)
        : AbstractShaderNode(graph, other.name()),
          origin(other.origin),
          ray(other.ray),
          groundZ(other.groundZ),
          color(other.color) {}

public:
    /// @brief Viewpoint origin
    Input<Vec3f> origin = {"origin", Vec3f(0)};
    /// @brief View direction
    Input<Vec3f> ray = {"ray", Vec3f(0,1,0)};
    /// @brief Ground Z-coordinate
    Input<float> groundZ = {"groundZ", 0.0f};
    /// @brief Fragment color
    Output<RGB> color = {"color"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<Skybox>(new Skybox(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override {
        visitor->visit(this);
    };
};

/// @brief Fetch the barycentric coordinates for a fragment
class BarycentricCoordinate : public AbstractShaderNode {
    template <typename T> friend class NodeFactory;
    BarycentricCoordinate(AbstractNodeContainer* graph) : AbstractShaderNode(graph, "Barycentric Coord") {}
    BarycentricCoordinate(AbstractNodeContainer* graph, const BarycentricCoordinate& other)
        : AbstractShaderNode(graph, other.name()),
          noPerspective(other.noPerspective), xyz(other.xyz) {}

public:
    /// @brief Compile-time parameter for whether or not the barycentric is perspective-transformed
    bool noPerspective { false };

    /// @brief Barycentric coordinate
    Output<Vec3f> xyz = {"xyz"};

    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<BarycentricCoordinate>(new BarycentricCoordinate(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); };
};

/// @brief Binding to a shader parameter
template <typename Value>
class ParameterBinding : public BindingNode {
    template<typename T> friend class NodeFactory;
    ParameterBinding(AbstractNodeContainer* graph, std::string_view name)
        : BindingNode(graph, std::string("param:") + std::string(name)) { m_name = name; }
    ParameterBinding(AbstractNodeContainer* graph, const ParameterBinding& other)
        : BindingNode(graph, other.name()) { m_name = other.m_name; }
public:
    /// @brief Value of the parameter
    Output<Value> value = {"value"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<ParameterBinding>(
            new ParameterBinding(target, *this)));
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return hotfish::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::MATERIAL; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::ALL; }
};

/// @brief Binding to a vertex attribute
template <typename Value>
class VertexAttributeBinding : public BindingNode {
    template<typename T> friend class NodeFactory;
    VertexAttributeBinding(AbstractNodeContainer* graph, std::string_view name, bool raw = false)
        : BindingNode(graph, std::string("vertex:") + std::string(name)), raw(raw) { m_name = name; }
    VertexAttributeBinding(AbstractNodeContainer* graph, const VertexAttributeBinding& other)
        : BindingNode(graph, other.name()), raw(other.raw) { m_name = other.m_name; }
public:
    const bool raw; ///< Interpolate without an automatic object-to-world transform.
    /// @brief Value of the parameter
    Output<Value> value = {"value"};
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<VertexAttributeBinding>(
            new VertexAttributeBinding(target, *this)));
    }
    /// @brief GLSL type of the value
    GLSLType glType() const override { return hotfish::glType<Value>(); }
    /// @brief Scope of the binding (material parameter)
    BindingScope scope() const override { return BindingScope::VERTEX; }
    /// @brief Output value of the binding
    AbstractOutput* valueOutput() override { return &value; }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::VERTEX; }
};

//---------------------------------------- Convenience --------------------------------------------

/// @brief Wrapper for a pointer to an output pin, permitting convenience
/// methods and operators
/// @tparam Operand Type of output from the pin
template <typename Operand>
struct OutputRef {
    /// @brief Binary operations for this node type
    using BinOp = TypedBinaryOperation<Operand>;
    /// @brief Unique pointers to binary operations
    using uptr = std::unique_ptr<BinOp>;
    /// @brief The output pin referenced
    Output<Operand>* output;
    /// @brief Implicit construction from an output pin
    OutputRef(Output<Operand>* output) : output(output) {}
    /// @brief Implicit conversion to an output pin pointer
    operator Output<Operand>*() const { return output; }
    /// @brief Dereference as an output pin
    Output<Operand>* operator->() const {
        return const_cast<Output<Operand>*>(output);
    }
    /// @brief Multiply two outputs together
    /// @param x1 First output
    /// @param x2 Second output
    /// @return An `OutputRef` for the output pin of the multiplication operation
    friend inline OutputRef<Operand> operator*(const OutputRef<Operand>& x1, const OutputRef<Operand>& x2) {
        if (x1->graph() != x2->graph())
            throw std::logic_error(
                "Cannot multiply pins from two different graphs");
        auto n = x1->graph()->add(uptr(new BinOp(x1->graph(), BinaryOperator::multiply)));
        n->in1 = x1.output;
        n->in2 = x2.output;
        return &n->out;
    }

    /// @brief Add two outputs together
    /// @param x1 First output
    /// @param x2 Second output
    /// @return An `OutputRef` for the output pin of the addition operation
    friend inline OutputRef<Operand> operator+(const OutputRef<Operand>& x1, const OutputRef<Operand>& x2) {
        if (x1->graph() != x2->graph()) throw std::logic_error("Cannot add pins from two different graphs");
        auto n = x1->graph()->add(uptr(new BinOp(x1->graph(), BinaryOperator::add)));
        n->in1 = x1.output;
        n->in2 = x2.output;
        return &n->out;
    }

    /// @brief Subtract two outputs
    /// @param x1 First output
    /// @param x2 Second output
    /// @return An `OutputRef` for the output pin of the subtraction operation
    friend inline OutputRef<Operand> operator-(const OutputRef<Operand>& x1, const OutputRef<Operand>& x2) {
        if (x1->graph() != x2->graph()) throw std::logic_error("Cannot add pins from two different graphs");
        auto n = x1->graph()->add(uptr(new BinOp(x1->graph(), BinaryOperator::subtract)));
        n->in1 = x1.output;
        n->in2 = x2.output;
        return &n->out;
    }
};

namespace {

struct Missing {};

template <typename T>
inline constexpr bool is_missing(const T&) {
    return false;
}

inline constexpr bool is_missing(const Missing&) { return true; }

}  // namespace

/// @brief CRT base class for a node factory, implementing convenience methods
/// @tparam Concrete Concrete type of the factory inheriting this class
template <typename Concrete>
class NodeFactory : public AbstractNodeContainer {
private:
    template <typename T, typename X, typename S = T>
    void attach(Input<T>& input, X x) {
        if constexpr(is_missing(x))
            ;
        else if constexpr(std::is_convertible_v<X, S>)
            input = T(x);
        else if constexpr(std::is_convertible_v<X, std::string_view>)
            input = binding(x);
        else
            input = x;
    }

    template <typename A1, typename A2>
    inline auto makeBinary(BinaryOperator oper, A1&& x1, A2&& x2) 
        -> decltype(OutputRef{std::forward<A1>(x1)} * OutputRef{std::forward<A2>(x2)}) {
        using RType = decltype(OutputRef{std::forward<A1>(x1)} * OutputRef{std::forward<A2>(x2)});
        using BinOp = typename RType::BinOp;
        auto r1 = OutputRef(std::forward<A1>(x1));
        auto r2 = OutputRef(std::forward<A2>(x2));
        auto opn = add<BinOp>(oper);
        opn->in1 = r1;
        opn->in2 = r2;
        return &opn->out;
    }

public:
    /// @brief Add a new node to the graph
    /// @tparam Node node type
    /// @tparam ...Args constructor argument types
    /// @param ...args constructor arguments for the node
    /// @return The newly-created node
    template <typename Node, typename... Args>
    Node* add(Args&&... args) {
        return AbstractNodeContainer::add(
            std::unique_ptr<Node>(new Node(this, std::forward<Args>(args)...)));
    }

    /// @brief Create a reference to an output pin
    /// @tparam T Type of output
    /// @param p The pin
    /// @return An `OutputRef`
    template <typename T>
    inline OutputRef<T> pin(Output<T>& p) {
        return &p;
    }

    /// Add an inline ray query. For visibility, direction is the target and hit is the visible fraction (0 or 1).
    RayQuery* rayQuery(std::shared_ptr<RayScene> scene, bool segment = false, uint8_t mask = 255) {
        if (!scene) throw std::invalid_argument("expected a ray scene");
        return add<RayQuery>(std::move(scene), segment, mask);
    }

    /// @brief Render a fragment
    /// @param color Color to render
    inline Output<RGBA>* frag(OutputRef<RGBA> color) {
        auto node = add<FragmentColor>();
        return node->color = color;
    }

    /// @brief Sample a texture
    /// @param uri Texture image URI
    /// @param uv UV coordinates
    template <typename UV = Missing>
    inline OutputRef<RGBA> tex(std::string_view uri, UV uv = UV()) {
        auto tex = add<TextureSample>();
        tex->image = binding(uri);
        if constexpr (!is_missing(uv)) {
            if constexpr (std::is_convertible_v<UV, std::string_view>)
                tex->uv = binding(uv);
            else
                tex->uv = uv;
        }
        return &tex->rgba;
    }

    /// @brief Physically-based rendering
    /// @param bc Base color
    /// @param m Metallicity
    /// @param r Roughness
    /// @param ior Index of refraction
    /// @param a Alpha channel
    /// @param n Surface normal
    /// @param occlusion Indirect diffuse visibility
    /// @return An rgba color
    template <typename BC = Missing, typename M = Missing, typename R = Missing,
              typename IOR = Missing, typename A = Missing, typename N = Missing, typename AO = Missing>
    inline OutputRef<RGBA> pbr(BC bc = BC(), M m = M(), R r = R(),
                               IOR ior = IOR(), A a = A(), N n = N(), AO occlusion = AO()) {
        auto node = add<PhysicallyBasedMaterial>();
        if constexpr (!is_missing(bc)) {
            if constexpr (std::is_same_v<BC, RGB>)
                node->baseColor = bc;
            else
                node->baseColor = toRGB(bc);
        }
        attach(node->metallic, m);
        attach(node->roughness, r);
        attach(node->IOR, ior);
        attach(node->alpha, a);
        attach(node->normal, n);
        attach(node->occlusion, occlusion);
        return &node->color;
    }

    /// @brief Split a 4-vector into its components
    inline Vec4Split* split(OutputRef<Vec4f> xyzw) {
        auto n = add<Vec4Split>();
        n->xyzw = xyzw;
        return n;
    }

    /// @brief Split a 3-vector into its components
    inline Vec3Split* split(OutputRef<Vec3f> xyz) {
        auto n = add<Vec3Split>();
        n->xyz = xyz;
        return n;
    }

    /// @brief Split an RGBA color into its components
    inline RGBASplit* split(OutputRef<RGBA> rgba) {
        auto n = add<RGBASplit>();
        n->rgba = rgba;
        return n;
    }

    /// @brief Make a vec2 from its components
    template<typename X = Missing, typename Y = Missing>
    inline OutputRef<Vec2f> makeVec2(X x = X(), Y y = Y()) {
        auto n = add<MakeVec2>();
        n->x = x;
        n->y = y;
        return &n->xy;
    }

    /// @brief Make an RGB color from its components
    template<typename R, typename G, typename B>
    inline OutputRef<RGB> makeRGB(R r, G g, B b) {
        auto n = add<MakeRGB>();
        n->r = r;
        n->g = g;
        n->b = b;
        return &n->rgb;
    }

    /// @brief Make an RGBA color from its components
    template<typename R, typename G, typename B, typename A>
    inline OutputRef<RGBA> makeRGBA(R r, G g, B b, A a) {
        auto n = add<MakeRGBA>();
        n->r = r;
        n->g = g;
        n->b = b;
        n->a = a;
        return &n->rgba;
    }

    /// @brief Make an RGBA color from its components
    template<typename RGB, typename A>
    inline OutputRef<RGBA> makeRGBA(RGB rgb, A a) {
        auto n = add<MakeRGBA>();
        if constexpr (std::is_same_v<RGB, OutputRef<hotfish::RGB>>) {
            auto s = split(rgb);
            n->r = &s->r;
            n->g = &s->g;
            n->b = &s->b;
        } else if constexpr (std::is_same_v<RGB, hotfish::RGB>) {
            n->r = rgb.r;
            n->g = rgb.g;
            n->b = rgb.b;
        } else {
            n->r = rgb;
            n->g = rgb;
            n->b = rgb;
        }
        n->a = a;
        return &n->rgba;
    }

    /// @brief Take the RGB components of an RGBA color
    inline OutputRef<RGB> toRGB(OutputRef<RGBA> rgba) {
        auto s = split(rgba);
        return makeRGB(&s->r, &s->g, &s->b);
    }

    /// @brief Split an RGB color into its components
    inline RGBSplit* split(OutputRef<RGB> rgb) {
        auto n = add<RGBSplit>();
        n->rgb = rgb;
        return n;
    }

    /// @brief Convert a normal in local (model) space to world space
    /// @param vector Input normal
    /// @return Reference to output pin
    inline OutputRef<Vec3f> localToWorld(OutputRef<Vec3f> vector) {
        auto ltw = add<LocalToWorld>();
        ltw->local = vector;
        return &ltw->world;
    }

    /// Read the original mesh position in object space.
    inline OutputRef<Vec3f> objectPosition() { return vertexAttr<Vec3f>("position", true); }

    /// Read the shaded surface position in world space in a fragment shader.
    inline OutputRef<Vec3f> worldPosition() { return &add<SurfacePosition>(VectorSpace::World)->position; }

    /// Read the shaded surface position in view space in a fragment shader.
    inline OutputRef<Vec3f> viewPosition() { return &add<SurfacePosition>(VectorSpace::View)->position; }

    /// Transform a 3-vector between object, world, or view space.
    template <typename T>
    OutputRef<Vec3f> transformCoordinate(T value, VectorSpace source, VectorSpace target, VectorTransform kind) {
        auto* node = add<CoordinateTransform>(source, target, kind);
        attach(node->value, value);
        return &node->result;
    }

    /// @brief Get the camera position in world space
    inline OutputRef<Vec3f> cameraPos() {
        auto cp = add<CameraPosition>();
        return &cp->position;
    }

    /// @brief Get the normalized direction from the camera to the pixel
    inline OutputRef<Vec3f> cameraRay() {
        auto cr = add<CameraRay>();
        return &cr->ray;
    }

    /// @brief Draws a far horizon plane, and for convenience returns the
    /// camera ray
    inline OutputRef<Vec3f> horizonPlane() {
        add<HorizonPlane>();
        return cameraRay();
    }

    /// @brief Calculate the skybox color
    /// @tparam Z Parameter type of `groundZ`
    /// @param origin Viewpoint origin
    /// @param ray Viewpoint direction
    /// @param groundZ Ground Z-coordinate
    /// @return The color visible in the given direction
    template<typename Z = Missing>
    inline OutputRef<RGB> skybox(OutputRef<Vec3f> origin, OutputRef<Vec3f> ray, Z groundZ = Z()) {
        auto sb = add<Skybox>();
        sb->origin = origin;
        sb->ray = ray;
        attach(sb->groundZ, groundZ);
        return &sb->color;
    }

    /// @brief Bind to a shader parameter of a given type
    template <typename Value>
    inline OutputRef<Value> param(std::string_view name) {
        return &add<ParameterBinding<Value>>(name)->value;
    }

    /// @brief Look up (index) an element of an array
    /// @param array The array to index
    /// @param index Index into the array
    template <typename T, typename A, typename I>
    inline OutputRef<T> lookup(A array, I index) {
        auto res = add<TypedArrayLookup<T>>();
        res->index = index;
        res->array = array;
        return &res->item;
    }

    /// @brief Get the value of a vertex attribute
    /// @tparam T Type of the attribute
    /// @param name Name of the attribute
    /// @param raw If true, interpolate the attribute without applying the automatic object-to-world transform.
    /// @return A pointer to an output providing the attribute value
    template <typename T>
    inline OutputRef<T> vertexAttr(std::string_view name, bool raw = false) {
        return &add<VertexAttributeBinding<T>>(name, raw)->value;
    }

    /// Apply a typed shader intrinsic. Arguments of vector intrinsics share the result type.
    template <typename T, typename... Args>
    OutputRef<T> intrinsic(Intrinsic function, Args... values) {
        auto* node = add<TypedIntrinsic<T, sizeof...(Args)>>(function);
        std::size_t i = 0;
        (attach(node->arguments[i++], values), ...);
        return &node->result;
    }

    /// @brief Create a constant float value
    inline OutputRef<float> k(float x) {
        auto cv = add<TypedConstantValue<float>>(x);
        return &cv->value;
    }

    /// @brief Create a constant Vec3 value
    inline OutputRef<Vec3f> k(Vec3f x) {
        auto* v = add<MakeVec3>();
        v->x = x.x;
        v->y = x.y;
        v->z = x.z;
        return &v->xyz;
    }

    /// @brief Multiply two values together
    ///
    /// For vector types, this means componentwise multiplication
    template <typename A1, typename A2>
    inline auto mul(A1&& x1, A2&& x2) -> decltype(OutputRef { std::forward<A1>(x1) } * OutputRef { std::forward<A2>(x2) }) {
        auto r1 = OutputRef(std::forward<A1>(x1));
        auto r2 = OutputRef(std::forward<A2>(x2));
        return r1 * r2;
    }

    /// @brief Take the minimum of two values
    template <typename A1, typename A2>
    inline auto min(A1&& x1, A2&& x2) {
        return makeBinary(BinaryOperator::min, std::forward<A1>(x1), std::forward<A2>(x2));
    }

    /// @brief Take the maximum of two values
    template <typename A1, typename A2>
    inline auto max(A1&& x1, A2&& x2) {
        return makeBinary(BinaryOperator::max, std::forward<A1>(x1), std::forward<A2>(x2));
    }

    /// @brief Raise `x1` to the power of `x2`
    template <typename A1, typename A2>
    inline auto pow(A1&& x1, A2&& x2) {
        return makeBinary(BinaryOperator::pow, std::forward<A1>(x1), std::forward<A2>(x2));
    }

    /// @brief Dot product of `x1` and `x2`
    template <typename V1, typename V2>
    inline OutputRef<float> dot(V1&& x1, V2&& x2) {
        auto dp = add<DotProduct3>();
        dp->v1 = x1;
        dp->v2 = x2;
        return &dp->dot;
    }

    /// @brief Retrieve barycentric coordinates
    /// @param noPerspective If `true`, the coordinates will not be perspective-transformed
    /// @return A `Vec3f` output containing the coordinates
    inline auto barycentric(bool noPerspective = false) {
        auto b = add<BarycentricCoordinate>();
        b->noPerspective = noPerspective;
        return &b->xyz;
    }
};

} // namespace hotfish::shader

#endif // INC_HOTFISH_SHADERS_NODES_HPP
