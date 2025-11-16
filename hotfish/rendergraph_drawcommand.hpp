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
        // state.pcs.textureIndex = textureIndex;
        // TODO
        state.pcsDirty = true;
    }
};

class DrawSetMaterialIndex : public DrawCommand {
public:
    int subpassId;
    int materialIndex;

    DrawSetMaterialIndex(int subpassId, int materialIndex)
        : subpassId(subpassId), materialIndex(materialIndex) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.geometryPass = (state.curSubpass->subpassId == subpassId);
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
        // state.pcs.jointTableIndex = jointTableIndex;
        // TODO
        state.pcsDirty = true;
    }
};

class DrawTransform : public DrawCommand {
   public:
    glm::mat4 transform;

    DrawTransform(Transform* transform) {
        this->transform = transform->get<glm::mat4>();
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

class DrawMesh : public DrawCommand {
public:
    std::vector<BufferRegionRef> vertexBuffers;
    std::vector<BufferRegion> bufPtrs;
    PrimitiveTopology topology;
    DType indexDType;
    int indexCount;
    BufferRegionRef indexBuffer;

    void draw(RgDrawState& state, DrawContext* dc) override {
        if (!state.geometryPass)
            return;
        if (state.topology != topology) {
            dc->primitiveTopology(topology);
            state.topology = topology;
        }
        if (true || state.pcsDirty) {
            dc->pushConstants(state.pcs);
            state.pcsDirty = false;
        }
        if (bufPtrs.size() != vertexBuffers.size())
            std::transform(vertexBuffers.begin(), vertexBuffers.end(),
                           std::back_inserter(bufPtrs),
                           [](auto it) { return it; });
        dc->vertexBuffers(0, bufPtrs.data(), bufPtrs.size());
        dc->indexBuffer(indexBuffer, indexDType);
        dc->drawIndices(indexCount);
    }
};

class DrawHorizon : public DrawCommand {
public:
    int subpassId;

    DrawHorizon(int subpassId): subpassId(subpassId) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        if (state.curSubpass->subpassId == subpassId) {
            dc->pushConstants(state.pcs);
            dc->drawVertices(3);
        }
    }
};

#endif  // INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP