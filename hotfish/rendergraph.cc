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
    for (auto d : drawables) delete d;
}

Buffer* RenderResources::createBuffer(Scene* scene, resource_t resource) {
    auto view = scene->resources[resource];
    auto buf = rg->allocateBuffer(view.size);
    buf->setData(view.data, view.size, 0);
    return buf;
}

Buffer* RenderResources::createStridedBuffer(
    Scene* scene, resource_t resource, size_t offset, size_t stride,
    size_t byteLength, DType sourceDType, size_t sourceDim, DType targetDType,
    size_t targetDim) {
    size_t count = (byteLength / stride);
    auto view = scene->resources[resource];
    auto bytes = repack(view.data + offset, stride, count, sourceDType,
                        sourceDim, targetDType, targetDim);
    auto buf = rg->allocateBuffer(bytes.size());
    buf->setData(bytes.data(), bytes.size(), 0);
    return buf;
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

HOTFISH_PUBLIC Drawable::Drawable() : pImpl(std::make_unique<impl>()) {}
HOTFISH_PUBLIC Drawable::~Drawable() {}

static void setJointMatrices(std::list<RigNode>& rigs, 
                             const glm::mat4& baseTransform, 
                             glm::mat4* matrices) {
    if (false) {
        for (auto& rig : rigs) {
            //rig.animation = glm::rotate(glm::mat4(1), 0.2f * sin(0.00001f*(float)clock()) * (1 + rig.jointMatrixIndex), glm::vec3(0,1,0));
            matrices[rig.jointMatrixIndex] = baseTransform * rig.MinvMjoint * rig.animation;
            setJointMatrices(rig.children, matrices[rig.jointMatrixIndex], matrices);
        }
    }
}

HOTFISH_PUBLIC void Joint::setRotation(float m[3][3]) {
    for (int i = 0; i < 3; ++ i)
        for (int j = 0; j < 3; ++ j)
            node->animation[i][j] = m[i][j];
}

static void drawDrawable(DrawContext* dc, const RgDrawState& initialState,
                         DrawCommand* command, RenderResources* rr,
                         const glm::mat4& baseTransform, std::list<RigNode>& rigs) {
    RgDrawState state = initialState;
    // state.jointMatrices = 
    //     rr->baseDescriptorSet->getPerFrameDataPointer<glm::mat4>(dc, rr->jointsMatrixBinding);
    setJointMatrices(rigs, baseTransform, state.jointMatrices);
    rr->startDraw(dc, state);
    rr->executeDraw(dc, command, state);
}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc) {
    if (pImpl->commands != nullptr)
        drawDrawable(dc, pImpl->initialState, pImpl->commands.get(), pImpl->rr,
                     glm::mat4(1), pImpl->rigRoots);
}

HOTFISH_PUBLIC void Drawable::draw(DrawContext* dc, const float transform[16]) {
    if (pImpl->commands != nullptr) {
        RgDrawState state(pImpl->initialState);
        state.pcs.model = glm::make_mat4(transform);
        drawDrawable(dc, state, pImpl->commands.get(), pImpl->rr,
                     state.pcs.model, pImpl->rigRoots);
    }
}

HOTFISH_PUBLIC Joint* Drawable::joint(joint_id id) {
    return &pImpl->joints[id];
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
