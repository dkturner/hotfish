#include <functional>
#include <mutex>
#include <utility>

#include "rendergraph.hpp"

static const glm::mat4 OpenGLToVulkan(1.0f,  0.0f, 0.0f, 0.0f,
                                      0.0f, -1.0f, 0.0f, 0.0f,
                                      0.0f,  0.0f, 1.0f, 0.0f,
                                      0.0f,  0.0f, 0.0f, 1.0f);

extern "C" uint8_t  interpass_frag_spv_data[];
extern "C" unsigned interpass_frag_spv_size;
extern "C" uint8_t  interpass_vert_spv_data[];
extern "C" unsigned interpass_vert_spv_size;


RenderResources::RenderResources(ResourceGroup* prg) {
    rg = prg->addResourceGroup();
    outputPass = {};
    lastWindowSize = {};
    uniforms.view =
        glm::lookAt(glm::vec3(0.0f, -40.0f, 25.0f), glm::vec3(0.0f, 0.0f, 5.0f),
                    glm::vec3(0.0f, 0.0f, 1.0f));
    uniforms.viewInv = glm::inverse(uniforms.view);
}

RenderResources::~RenderResources() {
}

Buffer* RenderResources::createBuffer(std::size_t size, hotfish::BufferUsage usage) {
    return rg->allocateBuffer(size, usage);
}

void RenderResources::startDraw(DrawContext* dc, RgDrawState& state) {
    auto windowSize = rg->window()->windowSize();
    if (windowSize != lastWindowSize) {
        uniforms.proj =
            OpenGLToVulkan *
            glm::perspective(glm::radians(45.0f),
                             windowSize.width / (float)windowSize.height, 0.1f,
                             1000.0f);
        uniforms.projInv = glm::inverse(uniforms.proj);
        lastWindowSize = windowSize;
    }
    dc->setUniform(baseDescriptorSet, uniformBinding, uniforms);
}

void RenderResources::executeDraw(DrawContext* dc, class DrawCommand* command, RgDrawState& state) {
    state.curPass = &outputPass;
    for (auto& subpass : outputPass.subpasses) {
        state.curSubpass = &subpass;
        dc->pipeline(subpass.pipeline);
        dc->descriptorSet(0, baseDescriptorSet);
        dc->descriptorSet(1, subpass.descriptorSet);
        command->draw(state, dc);
    }
}

void DrawableImpl::draw(DrawContext* dc, const float transform[16]) {
    if (commands) {
        RgDrawState state(initialState);
        state.pcs.model = glm::make_mat4(transform);
        rr->startDraw(dc, state);
        rr->executeDraw(dc, commands.get(), state);
    }
}

HOTFISH_PUBLIC RenderGraph::RenderGraph(std::unique_ptr<impl>&& pImpl)
    : pImpl(std::move(pImpl)) {}

HOTFISH_PUBLIC RenderGraph::~RenderGraph() {}

HOTFISH_PUBLIC Drawable* RenderGraph::drawable(drawable_id id) {
    return pImpl->resources.drawables[id];
}

HOTFISH_PUBLIC Window* RenderGraph::window() const {
    return pImpl->resources.rg->window();
}

HOTFISH_PUBLIC void RenderGraph::worldRay(WindowCoordinate coord,
                                          float result[2][3]) {
    auto ws = pImpl->resources.rg->window()->windowSize();
    glm::vec4 ndc =
        glm::vec4(glm::clamp<float>(coord.x / ws.width * 2 - 1, -1, 1),
                  glm::clamp<float>(2 * coord.y / ws.height - 1, -1, 1), 0, 1);
    glm::vec4 pixel_w = pImpl->resources.uniforms.viewInv *
                        (pImpl->resources.uniforms.projInv * ndc);
    pixel_w /= pixel_w.w;
    glm::vec4 ndc_far = glm::vec4(ndc.x, ndc.y, 1, 1);
    glm::vec4 far_w = pImpl->resources.uniforms.viewInv *
                      (pImpl->resources.uniforms.projInv * ndc_far);
    far_w /= far_w.w;
    glm::vec4 ray = glm::normalize(far_w - pixel_w);
    result[0][0] = pixel_w.x;
    result[0][1] = pixel_w.y;
    result[0][2] = pixel_w.z;
    result[1][0] = ray.x;
    result[1][1] = ray.y;
    result[1][2] = ray.z;
}

HOTFISH_PUBLIC WindowCoordinate RenderGraph::screenCoordinate(float x, float y,
                                                              float z) {
    auto xyz = glm::vec4(x, y, z, 1);
    xyz =
        pImpl->resources.uniforms.proj * (pImpl->resources.uniforms.view * xyz);
    xyz /= xyz.w;
    auto ws = pImpl->resources.rg->window()->windowSize();
    return WindowCoordinate{.x = (xyz.x + 1) / 2 * ws.width,
                            .y = (xyz.y + 1) / 2 * ws.height};
}

HOTFISH_PUBLIC float RenderGraph::elapsedSeconds(DrawContext* dc) {
    using float_seconds = std::chrono::duration<float>;
    float_seconds dt = dc->timestamp() - pImpl->t0;
    return dt.count();
}

HOTFISH_PUBLIC void RenderGraph::slerpCamera(float cpos[3], float fp[3],
                                             float up[3],
                                             float transitionTime) {
    // TODO: slerp
    pImpl->resources.uniforms.view = glm::lookAt(
        glm::vec3(cpos[0], cpos[1], cpos[2]), glm::vec3(fp[0], fp[1], fp[2]),
        glm::vec3(up[0], up[1], up[2]));
    pImpl->resources.uniforms.viewInv =
        glm::inverse(pImpl->resources.uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::setCamera(float m[4][4]) {
    pImpl->resources.uniforms.view = glm::mat4(
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3]);
    pImpl->resources.uniforms.viewInv =
        glm::inverse(pImpl->resources.uniforms.view);
}

HOTFISH_PUBLIC void RenderGraph::PVptrs(float*& view, float*& viewInv,
                                        float*& proj, float*& projInv) const {
    view = glm::value_ptr(pImpl->resources.uniforms.view);
    viewInv = glm::value_ptr(pImpl->resources.uniforms.viewInv);
    proj = glm::value_ptr(pImpl->resources.uniforms.proj);
    projInv = glm::value_ptr(pImpl->resources.uniforms.projInv);
}
