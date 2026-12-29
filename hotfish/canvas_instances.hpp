// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#ifndef INC_HOTFISH_CANVAS_INSTANCES_HPP
#define INC_HOTFISH_CANVAS_INSTANCES_HPP

#include "canvas_internal.hpp"

namespace hotfish::canvas::detail {

struct StylesheetCache {
    std::filesystem::path path;
    std::unique_ptr<Canvas> document;
};

std::unique_ptr<Node> resolveAttributes(const Node& node, const PropertyValue& scope, StylesheetCache& cache);

// A layout occurrence borrows its authored node. Its scope and identity are shared by
// all layout passes and input dispatch for this update.
struct NodeInstance {
    const Node& authored;
    std::unique_ptr<Node> resolved;
    const Node& node;
    PropertyValue scope;
    std::string prefix;
    std::uint64_t id;
    const NodeInstance* parent;
    std::vector<NodeInstance> items;
    std::exception_ptr expansionError;

    const std::vector<NodeInstance>& children() const {
        if (expansionError) std::rethrow_exception(expansionError);
        return items;
    }
};

class CanvasInstances {
public:
    void rebuild(const Canvas& canvas, const PropertyValue& scope) {
        if (!canvas.listBinding.empty()) fail(canvas.source, "list-binding is unsupported on canvas");
        byId.clear();
        hasBindings = false;
        root.emplace(makeInstance(canvas, scope, {}, canvas.id(), nullptr));
        decltype(identities) live;
        expand(*root, live);
        identities = std::move(live);
    }

    const NodeInstance* find(std::uint64_t id) const {
        auto found = byId.find(id);
        return found == byId.end() ? nullptr : found->second;
    }

    // Release borrowed application data after the frame. Keep only the identity keys.
    void clear() { byId.clear(); root.reset(); }

    std::optional<NodeInstance> root;
    bool hasDynamicLayout() const { return hasBindings; }
    const Canvas& canvas() const { return static_cast<const Canvas&>(root->node); }

private:
    using IdentityMap = std::map<std::tuple<std::uint64_t, std::uint64_t, std::string>, std::uint64_t>;
    IdentityMap identities;
    std::uint64_t nextId = UINT64_MAX;
    bool hasBindings = false;
    StylesheetCache stylesheet;
    std::unordered_map<std::uint64_t, const NodeInstance*> byId;

    NodeInstance makeInstance(const Node& authored, const PropertyValue& scope, std::string prefix,
                              std::uint64_t id, const NodeInstance* parent) {
        auto resolved = resolveAttributes(authored, scope, stylesheet);
        hasBindings |= bool(resolved);
        const Node& node = resolved ? *resolved : authored;
        return {authored, std::move(resolved), node, scope, std::move(prefix), id, parent};
    }

    void expand(NodeInstance& instance, IdentityMap& live) {
        byId.emplace(instance.id, &instance);
        const auto* container = dynamic_cast<const Container*>(&instance.authored);
        if (!container) return;
        try {
            appendChildren(instance, *container, live);
        } catch (const std::runtime_error&) {
            // Hidden or clipped containers need not have data for their children yet.
            instance.expansionError = std::current_exception();
            return;
        }
        // Take addresses only after the sibling vector has reached its final size.
        for (auto& child : instance.items) expand(child, live);
    }

    void appendChildren(NodeInstance& instance, const Container& container, IdentityMap& live) {
        for (const auto& child : container.children) {
            auto append = [&](const PropertyValue& scope, std::string prefix, std::string record = {}) {
                auto id = child->id();
                if (!prefix.empty()) {
                    // Paths for writes use today's indices. Identity follows the parent and record.
                    auto key = std::tuple{instance.id, id, std::move(record)};
                    auto found = identities.find(key);
                    id = found == identities.end() ? nextId-- : found->second;
                    if (!live.emplace(std::move(key), id).second) fail(child->source, "duplicate record-key");
                }
                instance.items.push_back(makeInstance(*child, scope, std::move(prefix), id, &instance));
            };
            if (child->listBinding.empty()) {
                if (!child->recordKey.empty()) fail(child->source, "record-key requires list-binding");
                append(instance.scope, instance.prefix);
            } else {
                hasBindings = true;
                const auto path = instance.prefix + child->listBinding;
                std::size_t index = 0;
                for (const auto& item : listItems(instance.scope, child->listBinding, child->source)) {
                    const auto position = std::to_string(index++);
                    auto key = child->recordKey.empty() ? position :
                        evaluate(item, child->recordKey, child->source, [](const auto& value) { return toString(value); });
                    append(item, path + "[" + position + "].", std::move(key));
                }
            }
        }
    }
};

} // namespace hotfish::canvas::detail
#endif
