// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Shader graph values, bindings, validation, and GLSL emission.

#ifndef INC_HOTFISH_SHADERS_GRAPH_HPP
#define INC_HOTFISH_SHADERS_GRAPH_HPP

#include <list>
#include <unordered_map>
#include <variant>
#include <hotfish/hotfish.hpp>
#include <hotfish/shaders/nodes.hpp>

namespace hotfish::shader {

/// A typed, structured fragment subgraph. Inputs and outputs cross the block
/// boundary by value. Loop variables and branch temporaries stay local.
class ShaderBlock : public AbstractShaderNode {
    template<class T> friend class NodeFactory;
    template<template<class> class Pin>
    using Pins = std::list<std::variant<Pin<float>, Pin<Vec2f>, Pin<Vec3f>, Pin<Vec4f>>>;
    Pins<Input> arguments;
    Pins<Output> results;
    ShaderBlock(AbstractNodeContainer* graph, const ShaderBlock& src)
        : AbstractShaderNode(graph, src.name()), arguments(src.arguments), results(src.results),
          body(src.body), helpers(src.helpers), buffers(src.buffers), scene(src.scene) {}
    ShaderBlock(AbstractNodeContainer* graph, std::string body, std::string helpers)
        : AbstractShaderNode(graph, "Subgraph"), body(std::move(body)), helpers(std::move(helpers)) {}
public:
    struct Storage {
        std::weak_ptr<Buffer> buffer;
        std::string type;
    };
    std::string body, helpers;
    std::vector<Storage> buffers;
    std::shared_ptr<RayScene> scene;

    template<class T> void argument() {
        arguments.emplace_back(std::in_place_type<Input<T>>, "arg" + std::to_string(arguments.size()), T{});
    }
    template<class T> void result() {
        results.emplace_back(std::in_place_type<Output<T>>, "out" + std::to_string(results.size()));
    }
    HOTFISH_PUBLIC void bind(Buffer& buffer, std::string type);
    AbstractShaderNode* copy(AbstractNodeContainer* target) const override {
        return target->add(std::unique_ptr<ShaderBlock>(new ShaderBlock(target, *this)));
    }
    NodeStageValidity stageValidity() const override { return NodeStageValidity::FRAGMENT; }
    void receive(AbstractShaderNodeVisitor* visitor) override { visitor->visit(this); }
};

/// @brief Represents a vertex input to a shader graph
///
/// This is a contract for information the shader expects to be able to extract for
/// each vertex. At later compilation and binding stages, the exact location and layout
/// will be determined.
struct VertexParameter {
    GLSLType type;              ///< GLSL type
    std::string name;           ///< Name of the parameter
    VectorSpace space = VectorSpace::Nonvector; ///< Space the vector belongs to (if a vector)
    VectorTransform transform = VectorTransform::Nontransforming; ///< Transformation class (if a vector)

    /// Create an empty vertex parameter for later assignment.
    VertexParameter() = default;
    /// @brief Construct with a type and name (nonvector, nontransforming)
    /// @param type Data type
    /// @param name Parameter name
    /// @param space Vector space (default is `Nonvector`)
    /// @param transform Vector transformation class (default is `Nontransforming`)
    VertexParameter(
        GLSLType type, std::string_view name,
        VectorSpace space = VectorSpace::Nonvector,
        VectorTransform transform = VectorTransform::Nontransforming)
        : type(type), name(name), space(space), transform(transform) {}
    /// @brief Construct from a `NameDef`
    /// @param nameDef Name and type
    VertexParameter(const NameDef& nameDef)
        : VertexParameter(nameDef.type, nameDef.name) {}
    /// @brief Vertex position parameter
    inline static VertexParameter position() { return { glType<Vec3f>(), "position", VectorSpace::Object, VectorTransform::Point }; }
    /// @brief Vertex normal parameter
    inline static VertexParameter normal() { return { glType<Vec3f>(), "normal", VectorSpace::Object, VectorTransform::Covector }; }
    /// @brief Vertex tangent parameter
    inline static VertexParameter tangent() { return { glType<Vec3f>(), "tangent", VectorSpace::Object, VectorTransform::Vector }; }
    /// @brief Vertex bitangent parameter
    inline static VertexParameter bitangent() { return { glType<Vec3f>(), "bitangent", VectorSpace::Object, VectorTransform::Vector }; }
    /// @brief Vertex texture coordinate
    inline static VertexParameter texCoord() { return { glType<Vec2f>(), "texcoord", VectorSpace::UV, VectorTransform::UV }; }
};

/// @brief A list of vertex parameters
typedef std::vector<VertexParameter> VertexParameters;

/// @brief A vertex input to a shader pipeline
///
/// This resolves the location, uniquely identifying the input to the shader.
/// `VertexInput` data is generated during compilation of a shader graph.
///
/// \see ShaderDef
/// \see ShaderGraph::compile
struct VertexInput {
    GLSLType type;    ///< GLSL type of the input
    std::string name; ///< (Unique) name of the input
    int location;     ///< (Unique) location of the input
};

class ShaderDef;

/// @brief A graph of shader nodes representing a pipeline of shader stages
///
/// "Shader graphs" in hotfish encapsulate several shader stages. A single
/// graph can represent flow from a compute shader to a vertex shader to
/// a fragment shader. Graphs may be somewhat loosely defined, and the gaps
/// will be filled in by the compiler. For example, one may omit the
/// @ref VertexPosition node altogether, and the compiler will add a suitable
/// default based on the vertex parameters available.
///
/// The idiomatic way to define a shader graph in code is using the convenience
/// methods defined in @ref NodeFactory, which allow a facsimile of shader code
/// to be used to define the graph. The following example illustrates.
///
/// @code{.cpp}
/// auto mrUv = g.lookup<Vec2f>(binding("texcoord"), binding("metallicRoughnessTextureUV")); 
/// auto mrTex = g.split(g.tex("metallicRoughnessTexture", mrUv)); 
/// auto texUv = g.lookup<Vec2f>(binding("texcoord"), binding("baseColorTextureUV"));
/// g.frag(g.pbr(
///     g.tex("baseColorTexture", texUv) * g.param<RGBA>("baseColorFactor"),
///     g.pin(mrTex->b) * g.param<float>("metallicFactor"),
///     g.pin(mrTex->g) * g.param<float>("roughnessFactor"),
///     1.4f, 1.0f,
///     binding("normal")
/// ));
/// @endcode
///
/// Each node in the graph has input and output pins, which can be linked together
/// many-to-one (i.e. one output can go to multiple inputs, but an input can only
/// connect to a single output). For convenience, this can be done as follows:
///
/// @code{.cpp}
/// nextNode->input = &prevNode->output;
/// @endcode
///
/// Once the graph is assembled, it can be linked to a set of vertex parameters
/// using @ref ShaderGraph::compile. This produces a @ref ShaderDef, consisting
/// of multiple @ref ShaderStageDef instances (one for each shader type in the
/// graph). Shader stages are then bound to a pipeline configuration using
/// @ref ShaderStageDef::bind. The resulting @ref ExecutableShaderStage can be
/// converted to GLSL code or SPIRV bytecode.
///
/// It can be helpful to visualize the generated shaders, and so @ref ShaderDef
/// provides a @ref ShaderDef::dotGraph method.
///
/// \see NodeFactory
/// \see Input
/// \see Output
class ShaderGraph : public NodeFactory<ShaderGraph> {
    std::list<std::unique_ptr<AbstractShaderNode>> m_nodes;
    std::list<NodeLink> m_links;

    template <typename Iterable, typename Item>
    int findIndex(const Iterable& list, const Item& item) {
        auto it = std::find(list.begin(), list.end(), item);
        if (it == list.end()) return -1;
        return std::distance(list.begin(), it);
    }

public:
    /// Create an empty shader graph.
    ShaderGraph() = default;

    /// @brief Copy constructor
    ShaderGraph(const ShaderGraph& other) {
        *this = other;
    }

    /// @brief Default move constructor
    ShaderGraph(ShaderGraph&& other) = default;

    /// @brief Copy assignment
    ShaderGraph& operator = (const ShaderGraph& other) {
        std::unordered_map<AbstractShaderNode*, AbstractShaderNode*> copies;
        for (auto& n : other.m_nodes) copies.insert_or_assign(n.get(), n->copy(this));
        for (auto& l : other.m_links) {
            auto sno = l.source->node();
            auto tno = l.target->node();
            if (!copies.contains(sno) || !copies.contains(tno))
                throw std::invalid_argument("a shader link crosses graphs");
            auto snc = copies.at(sno);
            auto tnc = copies.at(tno);
            auto sid = findIndex(sno->outputs(), l.source);
            auto tid = findIndex(tno->inputs(), l.target);
            m_links.push_back({snc->outputs()[sid], tnc->inputs()[tid]});
        }
        return *this;
    }

    inline AbstractShaderNode* add(std::unique_ptr<AbstractShaderNode>&& node) override {
        return m_nodes.emplace_back(std::move(node)).get();
    }

    using NodeFactory<ShaderGraph>::add;

    /// @brief Creates a link from an output to an input
    inline void link(AbstractOutput* from, AbstractInput* to) override {
        for (auto it = m_links.begin(); it != m_links.end(); ++ it) {
            if (it->target == to) {
                it->source = from;
                return;
            }
        }
        m_links.emplace_back(NodeLink { from, to });
    }

    inline void sandwich(AbstractInput* newInput, AbstractOutput* newOutput, AbstractInput* oldInput) override {
        for (auto& l : m_links) {
            if (l.target == oldInput)
                l.target = newInput;
        }
        m_links.push_back({ newOutput, oldInput });
    }

    /// @brief List of nodes in the graph
    poly_range<AbstractShaderNode*> nodes() const override {
        return poly_range<AbstractShaderNode*> { 
            ptr_iterator(m_nodes.begin()), 
            ptr_iterator(m_nodes.end()) };
    }
    /// @brief List of links between nodes
    poly_range<NodeLink&> links() const override {
        return poly_range<NodeLink&> { m_links.begin(), m_links.end() };
    }

    /// @brief Compile this graph to a shader definition
    HOTFISH_PUBLIC ShaderDef compile(const VertexParameters& vertexParameters) const;

    /// @brief Compile this graph to a shader definition
    /// @tparam ...Args Argument types, should be of type `VertexParameter`
    /// @param ...args `VertexParameter`s for each of the vertex parameters
    /// @return A @ref ShaderDef
    template <typename... Args>
    auto compile(Args&&... args) const
        -> std::enable_if_t<(std::is_convertible_v<Args, VertexParameter> && ...), ShaderDef>;
};

struct ExecutableShaderStage;
struct ShaderStageDefImpl;

/// @brief Data structures for a pipeline involving multiple shaders
///
/// This class describes parameters available via a material binding,
/// per-object push constants, and named texture slots (e.g. "base 
/// color texture") that can be used by the shader.
struct PipelineConfiguration {
    /// @brief Parameters for the pipeline
    StructureLayout parameters;
    /// @brief Push constants for the pipeline
    StructureLayout pushConstants;
    /// @brief Texture slots for the pipeline
    std::vector<std::string> textureSlots;
    /// Optional inline ray queries use the material set's second binding.
    std::shared_ptr<RayScene> rayScene;
    /// Read-only storage buffers captured by structured subgraphs.
    std::vector<ShaderBlock::Storage> storage;

    /// @brief Get the built-in configuration compatible with render graph
    ///
    /// This is initialized with built-in parameters, textures, and push
    /// constants, but may be extended with additional data.
    static PipelineConfiguration builtIn() {
        auto conf = PipelineConfiguration();
        // these push constants are built in and provided automatically
        // by the render graph
        conf.pushConstants.add<Mat4f>("model");
        conf.pushConstants.add<Mat4f>("modelInv");
        conf.pushConstants.add<int>("materialIndex");
        conf.pushConstants.add<float>("time");
        return conf;
    }
};

/// @brief A shader stage definition (e.g. fragment shader) - semi-compiled
struct ShaderStageDef {
    /// @brief The shader definition
    ShaderDef* shaderDef;

    /// @brief ShaderType -- note this is duplicative of the definition in the main hotfish header
    enum ShaderType {
        vertexShader                = 0x00000008, ///< Process vertices.
        tesselationControlShader    = 0x00000010, ///< Set patch data and tessellation levels.
        tesselationEvaluationShader = 0x00000020, ///< Evaluate positions on a tessellated patch.
        fragmentShader              = 0x00000080, ///< Shade fragments.
        computeShader               = 0x00000800, ///< Run compute workgroups.
    } /** @brief Type of shader */ type;

    /// @brief Construct a new stage of a given type
    HOTFISH_PUBLIC ShaderStageDef(ShaderDef* def, ShaderType type);
    /// @brief Move constructor
    HOTFISH_PUBLIC ShaderStageDef(ShaderStageDef&& other) noexcept;
    /// @brief Move assignment
    HOTFISH_PUBLIC ShaderStageDef& operator =(ShaderStageDef&& other) noexcept;
    /// @brief Copy constructor
    ShaderStageDef(const ShaderStageDef& other) = delete;
    /// @brief Copy assignment
    ShaderStageDef& operator =(const ShaderStageDef& other) = delete;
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

/// @brief A fully-bound shader stage which can be emitted as SPIRV bytecode
///
/// This object carries references and should not be stored long-term. It
/// represents a binding of a @ref ShaderStageDef to a @ref PipelineConfiguration.
/// This provides all the information required to generate SPIRV bytecode.
/// The GLSL code can also be extracted using the @ref ExecutableShaderStage::glsl()
/// method.
struct ExecutableShaderStage {
    /// @brief Reference to the stage definition
    const ShaderStageDef& def;
    /// @brief Reference to the parameter layout
    const PipelineConfiguration& pipeline;

    /// @brief Construct from a stage definition and a pipeline configuration
    ExecutableShaderStage(const ShaderStageDef& def,
                          const PipelineConfiguration& pipeline) noexcept
        : def(def), pipeline(pipeline) {}
    /// @brief Not copy-constructible
    ExecutableShaderStage(const ExecutableShaderStage&) = delete;
    /// @brief Not assignable
    ExecutableShaderStage& operator=(const ExecutableShaderStage&) = delete;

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
///
/// This class contains the result of instantiating a @ref ShaderGraph against a
/// set of vertex attributes. This results in a strictly-defined execution flow,
/// broken into multiple shader stages. Each stage in @ref ShaderDef::stages can
/// be bound to a @ref PipelineConfiguration, which describes buffer objects
/// available to the stage (for example, materials buffers). Such a binding is
/// represented by an @ref ExecutableShaderStage, which can be converted to
/// SPIRV bytecode.
class ShaderDef {
    friend class DefBuilder;
    std::unique_ptr<ShaderDefImpl> impl;

public:
    /// @brief Pointer to a stage
    using StagePtr = typename std::list<ShaderStageDef>::iterator;
    /// @brief The stages in this shader
    std::list<ShaderStageDef> stages;
    /// @brief The vertex inputs
    std::vector<VertexInput> vertexInputs;
    /// @brief Shader parameters
    std::vector<NameDef> parameters;
    /// @brief Default values for the parameters
    DynamicGLSLStruct defaultValues;
    /// @brief Shader push constants
    std::vector<NameDef> pushConstants;
    /// @brief Texture slots
    std::vector<std::string> textures;
    /// Scene referenced by inline ray queries, if any.
    std::shared_ptr<RayScene> rayScene;
    /// Read-only storage buffers captured by structured subgraphs.
    std::vector<ShaderBlock::Storage> storage;
    /// @brief Whether a fragment output blends over what is behind it (`FragmentColor::Coverage::Blended`)
    bool blended = false;
    bool alphaTested = false;
    bool deferredPbr = false;

    /// @brief Add a new stage of a specific type
    inline StagePtr add(ShaderStageDef::ShaderType type) {
        stages.emplace_back(this, type);
        return --stages.end();
    }

    /// Construct an empty shader definition.
    HOTFISH_PUBLIC ShaderDef();
    ShaderDef(const ShaderDef& other) = delete;
    /// @brief Move constructor
    HOTFISH_PUBLIC ShaderDef(ShaderDef&&) noexcept;
    /// @brief Copy assignment
    ShaderDef& operator =(const ShaderDef& other) = delete;
    /// @brief Move assignment
    HOTFISH_PUBLIC ShaderDef& operator =(ShaderDef&&) noexcept;
    /// @brief Destructor
    HOTFISH_PUBLIC ~ShaderDef();

    /// @brief Generate DOT code to visualize the shader pipeline
    HOTFISH_PUBLIC std::string dotGraph() const;

    /// @brief Generate a hash key for the definition
    ///
    /// While hashes are not guaranteed to be unique, it is exceedingly unlikely
    /// that two different shader graphs will produce the same hash. The hash
    /// is computed over the structure of the graph (i.e. ignoring names and
    /// default values). The intent is that this is useful for identifying
    /// duplicate graphs which can be merged, with low probability that the
    /// merge will fail. Hashes also support subgraph detection for the purpose
    /// of detecting generalizations of shaders, but note that for this use case
    /// the probability of a false positive is higher.
    /// @return A hash code for the definition
    HOTFISH_PUBLIC std::uint64_t hash() const;
};

template <typename... Args>
inline auto ShaderGraph::compile(Args&&... args) const 
    -> std::enable_if_t<(std::is_convertible_v<Args, VertexParameter> && ...), ShaderDef>
{
    auto arr = std::array<VertexParameter, sizeof...(Args)>{args...};
    auto va = VertexParameters(arr.begin(), arr.end());
    return compile(va);
}

/// @brief Convenience method to construct @ref hotfish::Shader objects
inline std::vector<uint32_t> toSpirv(const ExecutableShaderStage& stage) {
    return stage.spirv();
}

/// @brief Compiler error during assembly of shader pipeline
class HOTFISH_PUBLIC ShaderDefinitionError : public std::runtime_error {
public:
    hotfish::ShaderCompileError compileError;  ///< GLSL compiler error
    std::string dotGraph;                      ///< Shader graph
    PipelineConfiguration configuration;       ///< Pipeline configuration

    /// @brief Construct from a compiler error
    ShaderDefinitionError(const hotfish::ShaderCompileError& compileError,
                          const ShaderDef& def,
                          const PipelineConfiguration& config)
        : std::runtime_error(compileError.what()),
          compileError(compileError),
          dotGraph(def.dotGraph()),
          configuration(config) {}
};

} // namespace hotfish::shader

namespace std {

/// @brief Hash for @ref hotfish::shader::ShaderDef
template<> struct hash<hotfish::shader::ShaderDef> {
    /// @brief Compute a hash code
    std::size_t operator ()(const hotfish::shader::ShaderDef& def) const {
        return def.hash();
    }
};

}

#endif  // INC_HOTFISH_SHADERS_GRAPH_HPP
