#ifndef __INC_HOTFISH_HPP__
#define __INC_HOTFISH_HPP__

#include <memory>
#include <vector>
#include <string>


namespace hotfish {
    class Resource {
    protected:
        virtual ~Resource() = default;
    };


    typedef enum {
        vertex,
        fragment,
        geometry,
        compute
    } ShaderType;


    class Shader {
    public:
        Shader(const Shader& other) : array(other.array) { }
        Shader(const std::vector<uint32_t>& other) : array(other) { }
        Shader(const uint32_t* begin, const uint32_t* end) : array(begin, end)  { }
        Shader(const std::istream& stream);
        static Shader fromFile(std::string_view filename);
        static Shader compile(std::string_view source, ShaderType type);

        std::size_t sizeBytes() const {
            return array.size() * sizeof(uint32_t);
        }

        const uint32_t* data() const {
            return array.data();
        }

    private:
        std::vector<uint32_t> array;
    };


    class ShaderCompileError : std::exception {
    public:
        ShaderCompileError(const std::string& message) {
            this->message = message;
        }

        operator const std::string& () const {
            return this->message;
        }

    private:
        std::string message;
    };


    class Subpass : public Resource {
    protected:
        virtual ~Subpass() = default;
    };


    class RenderPass : public Resource {
    public:
        virtual Subpass& addSubpass() = 0;

    protected:
        virtual ~RenderPass() = default;
    };


    class Pipeline : public Resource {
    protected:
        virtual ~Pipeline() = default;
    };


    class Window;


    class PipelineBuilder {
    public:
        virtual ~PipelineBuilder() = default;
        virtual void vertexShader(const Shader& shader) = 0;
        virtual void fragmentShader(const Shader& shader) = 0;
        virtual Pipeline& attach(Subpass& subpass) = 0;
        virtual Pipeline& attach(RenderPass& renderPass) = 0;
        virtual Pipeline& attach(Window& window) = 0;

        void vertexShader(std::string_view shader) {
            vertexShader(Shader::compile(shader, ShaderType::vertex));
        }

        void fragmentShader(std::string_view shader) {
            fragmentShader(Shader::compile(shader, ShaderType::fragment));
        }
    };

    class ResourceGroup {
    public:
        virtual ~ResourceGroup() = default;
        virtual std::unique_ptr<ResourceGroup> addResourceGroup() = 0;
        virtual std::unique_ptr<PipelineBuilder> addPipeline() = 0;
        virtual RenderPass& addRenderPass() = 0;

        virtual const ResourceGroup* parent() const = 0;
    };


    class DrawContext {
    public:
        virtual void renderPass(RenderPass& renderPass) = 0;
        virtual void pipeline(Pipeline& pipeline) = 0;
        virtual void draw() = 0;
        virtual void present() = 0;
    };


    class Window : public ResourceGroup {
    public:
        virtual ~Window() = default;
        virtual bool shouldClose() = 0;
        virtual void pollEvents() = 0;
        virtual void close() = 0;
        virtual DrawContext& drawContext() = 0;

        void mainLoop() {
            while (!shouldClose())
                pollEvents();
        }

        static std::unique_ptr<Window> create();
    };


    struct DrawScope {
        DrawScope(Window& window) : context(window.drawContext()) { }
        ~DrawScope() { context.present(); }
        DrawContext* operator ->() { return &context; }
    private:
        DrawContext& context;
    };
}  // namespace hotfish

#endif