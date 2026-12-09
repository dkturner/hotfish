// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP
#define INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP

class DrawSharedStateList : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawSharedStateList;
    struct BakedState {
        using Command = DrawSharedStateList;
        BakedIdList children;
    };
    std::vector<DrawCommandPtr> children;

    DrawSharedStateList(Hydrator* cook, BakedState* cake)
        : DrawCommand(cook->resources),
          children(cook->getChildList(cake->children)) {}

    size_t size() const { return children.size(); }

    void draw(RgDrawState& state, DrawContext* dc) override {
        RgDrawState childState = state;
        for (auto& child : children) child->draw(childState, dc);
    }
};

class DrawList : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawList;
    struct BakedState {
        using Command = DrawList;
        BakedIdList children;
    };
    std::vector<DrawCommandPtr> children;

    DrawList(Hydrator* cook, BakedState* cake)
        : DrawCommand(cook->resources),
          children(cook->getChildList(cake->children)) {}

    size_t size() const { return children.size(); }

    void draw(RgDrawState& state, DrawContext* dc) override {
        for (auto& child : children) {
            RgDrawState childState = state;
            child->draw(childState, dc);
        }
    }
};

class DrawSetMaterialIndex : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawSetMaterialIndex;
    struct BakedState {
        using Command = DrawSetMaterialIndex;
        uint32_t subpassId;
        uint32_t materialIndex;
    };
    int subpassId;
    int materialIndex;

    DrawSetMaterialIndex(Hydrator* cook, BakedState* cake)
        : DrawCommand(cook->resources),
          subpassId(cake->subpassId),
          materialIndex(cake->materialIndex) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.geometryPass = (state.curSubpass->subpassId == subpassId);
        state.pcs.materialIndex = materialIndex;
        state.pcsDirty = true;
    }
};

class DrawTransform : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawTransform;
    struct BakedState {
        using Command = DrawTransform;
        glm::mat4 transform;
    };
    glm::mat4 transform;

    DrawTransform(Hydrator* cook, BakedState* cake)
        : DrawCommand(cook->resources), transform(cake->transform) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        state.pcs.model = state.pcs.model * transform;
        state.pcsDirty = true;
    }
};

class DrawMesh : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawMesh;
    struct BakedState {
        using Command = DrawMesh;
        PrimitiveTopology topology;
        DType indexDType;
        uint32_t indexCount;
        BakedStructList vertexBuffers;
        build_buffer_id indexBuffer;
    };

    std::vector<BufferRegionRef> vertexBuffers;
    std::vector<BufferRegion> vbufRegions;
    PrimitiveTopology topology;
    DType indexDType;
    uint32_t indexCount;
    BufferRegionRef indexBuffer;

    DrawMesh(Hydrator* cook, BakedState* cake) : DrawCommand(cook->resources) {
        auto vbp = reinterpret_cast<const build_buffer_id*>(
            cook->getStructData(cake->vertexBuffers));
        vertexBuffers.reserve(cake->vertexBuffers.count);
        std::transform(vbp, vbp + cake->vertexBuffers.count,
                       std::back_inserter(vertexBuffers), [cook](auto bufid) {
                           return cook->getBufferRef(bufid);
                       });
        vbufRegions.resize(vertexBuffers.size());
        topology = cake->topology;
        indexDType = cake->indexDType;
        indexCount = cake->indexCount;
        indexBuffer = cook->getBufferRef(cake->indexBuffer);
    }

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
        for (int i = 0; i < vertexBuffers.size(); ++ i)
            vbufRegions[i] = getBuffer(state, vertexBuffers[i]);
        if (!vbufRegions.empty())
            dc->vertexBuffers(0, vbufRegions.data(), vbufRegions.size());
        dc->indexBuffer(getBuffer(state, indexBuffer), indexDType);
        dc->drawIndices(indexCount);
    }
};

class DrawHorizon : public DrawCommand {
public:
    constexpr static StructTypeId TypeId = StructTypeId::DrawHorizon;
    struct BakedState {
        using Command = DrawHorizon;
        int subpassId;
    };
    int subpassId;

    DrawHorizon(Hydrator* cook, BakedState* cake)
        : DrawCommand(cook->resources), subpassId(cake->subpassId) {}

    void draw(RgDrawState& state, DrawContext* dc) override {
        if (state.curSubpass->subpassId == subpassId) {
            dc->pushConstants(state.pcs);
            dc->drawVertices(3);
        }
    }
};

#endif  // INC_HOTFISH_RENDERGRAPH_DRAWCOMMAND_HPP
