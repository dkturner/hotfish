#ifndef __INC_HOTFISH_HPP__
#define __INC_HOTFISH_HPP__

#include <memory>
#include <vector>
#include <string>


namespace hotfish {
    class Shader {
    public:
        Shader(const std::istream& stream);
        static Shader fromFile(const std::string& filename);

        std::size_t size() const {
            return array.size();
        }

        const char* data() const {
            return array.data();
        }

    private:
        std::vector<char> array;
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