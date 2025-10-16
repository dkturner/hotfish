#ifndef INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP
#define INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP

class DrawSharedStateList : public DrawCommand {
   public:
    std::vector<DrawCommandPtr> children;

    void add(DrawCommandPtr command) { children.push_back(std::move(command)); }
    size_t size() const { return children.size(); }
    void draw(RgDrawState& state, DrawContext* dc) override {
        RgDrawState childState = state;
        for (auto& child : children) child->draw(childState, dc);
    }
};

class DrawList : public DrawCommand {
   public:
    std::vector<DrawCommandPtr> children;

    void add(DrawCommandPtr command) { children.push_back(std::move(command)); }
    size_t size() const { return children.size(); }
    void draw(RgDrawState& state, DrawContext* dc) override {
        for (auto& child : children) {
            RgDrawState childState = state;
            child->draw(childState, dc);
        }
    }
};

class DrawSetTextureIndex : public DrawCommand {
   public:
    int textureIndex;

    DrawSetTextureIndex(int textureIndex) : textureIndex(textureIndex) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.textureIndex = textureIndex;
        state.pcsDirty = true;
    }
};

class DrawSetMaterialIndex : public DrawCommand {
   public:
    int materialIndex;

    DrawSetMaterialIndex(int materialIndex) : materialIndex(materialIndex) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.materialIndex = materialIndex;
        state.pcsDirty = true;
    }
};

class DrawSetSkin : public DrawCommand {
   public:
    int jointTableIndex;

    DrawSetSkin(int jointTableIndex) {
        this->jointTableIndex = jointTableIndex;
    }

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.jointTableIndex = jointTableIndex;
        state.pcsDirty = true;
    }
};

class DrawTransform : public DrawCommand {
   public:
    glm::mat4 transform;

    DrawTransform(Transform* transform) {
        this->transform = transform->asGL<glm::mat4>();
    }
    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.model = state.pcs.model * transform;
        state.pcsDirty = true;
    }
};

class DrawJointTransform : public DrawCommand {
   public:
    int jointIndex;
    DrawCommandPtr next;

    DrawJointTransform(int jointIndex, DrawCommandPtr next)
        : jointIndex(jointIndex), next(std::move(next)) {}
    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.model = state.pcs.model * state.jointMatrices[jointIndex];
        state.pcsDirty = true;
        next->draw(state, dc);
    }
};

class DrawMeshPlaceholder : public DrawCommand {
   public:
    std::vector<BufferRegion> vertexBuffers;
    std::vector<int> vertexBufferIndices;
    PrimitiveTopology topology;
    DType indexDType;
    int indexCount;
    BufferRegion indexBuffer;
    int indexBufferIndex;
    std::optional<TransparentObject> transparent;

    void draw(RgDrawState& state, DrawContext* dc) override {
        throw std::runtime_error(
            "render graph must be compiled before being executed");
    }
};

class DrawMesh : public DrawCommand {
   public:
    std::vector<BufferRegion> vertexBuffers;
    PrimitiveTopology topology;
    DType indexDType;
    int indexCount;
    BufferRegion indexBuffer;
    std::optional<TransparentObject> transparent;

    DrawMesh(DrawMeshPlaceholder* ph, std::vector<Buffer*>& bufs) {
        for (int i = 0; i < ph->vertexBuffers.size(); ++i) {
            vertexBuffers.emplace_back(BufferRegion{
                .buffer = bufs[ph->vertexBufferIndices[i]],
                .byteOffset = ph->vertexBuffers[i].byteOffset,
                .byteSize = ph->vertexBuffers[i].byteSize,
            });
        }
        this->topology = ph->topology;
        this->indexDType = ph->indexDType;
        this->indexCount = ph->indexCount;
        this->indexBuffer = ph->indexBuffer;
        this->indexBuffer.buffer = bufs[ph->indexBufferIndex];
        this->transparent = ph->transparent;
    }

    void draw(RgDrawState& state, DrawContext* dc) override {
        if (transparent.has_value()) {
            auto& topi = (*state.topi)[transparent->index];
            if (!topi.drawing) {
                if (state.geometryPass) {
                    auto xf = topi.uniforms->proj * topi.uniforms->view *
                              state.pcs.model;
                    auto bbmin = xf * transparent->bboxMin;
                    auto bbmax = xf * transparent->bboxMax;
                    bbmin /= bbmin.w;
                    bbmax /= bbmax.w;
                    topi.bboxProjMin = bbmin;
                    topi.bboxProjMax = bbmax;
                }
                return;
            }
        } else if (!state.geometryPass)
            return;
        if (state.topology != topology) {
            dc->primitiveTopology(topology);
            state.topology = topology;
        }
        if (true || state.pcsDirty) {
            dc->pushConstants(state.pcs);
            state.pcsDirty = false;
        }
        dc->vertexBuffers(0, vertexBuffers.data(), vertexBuffers.size());
        dc->indexBuffer(indexBuffer, indexDType);
        dc->drawIndices(indexCount);
    }
};

#endif  // INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP