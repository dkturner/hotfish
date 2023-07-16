#ifndef __INC_HOTFISH_HPP__
#define __INC_HOTFISH_HPP__

#include <memory>
#include <vector>
#include <string>


namespace hotfish {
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
        static Shader fromFile(const std::string& filename);
        static Shader compile(const std::string& source, ShaderType type);

        std::size_t size() const {
            return array.size();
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


    class Pipeline {
    public:
        virtual ~Pipeline() {}
    };


    class PipelineBuilder {
    public:
        virtual ~PipelineBuilder() {}
        virtual void vertexShader(const Shader& shader) = 0;
        virtual void fragmentShader(const Shader& shader) = 0;
        virtual std::shared_ptr<Pipeline> build() = 0;
    };


    class Window {
    public:
        virtual ~Window() {}
        virtual bool shouldClose() = 0;
        virtual void update() = 0;
        virtual void close() = 0;
        virtual std::unique_ptr<PipelineBuilder> newPipeline() = 0;
        virtual void outputPipeline(std::shared_ptr<Pipeline> pipeline) = 0;

        void mainLoop() {
            while (!shouldClose())
                update();
        }

        static std::shared_ptr<Window> create();
    };
}

#endif