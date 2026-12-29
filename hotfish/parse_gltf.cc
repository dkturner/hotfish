// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#define HOTFISH_SAUCE
#define GLM_ENABLE_EXPERIMENTAL
#include "common.hpp"
#include "scene_animation.hpp"
#include <hotfish/scenegraph.hpp>
#include <hotfish/shadergraph.hpp>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <algorithm>
#include <cstring>
#include <map>
#include <memory_resource>
#include <numeric>
#include <unordered_map>
#include <utility>

using namespace hotfish;
using namespace hotfish::scene;
using namespace hotfish::shader;

namespace {

// basic_json default-constructs its allocator both when creating and when destroying
// a value. Keep the pool active for the document's whole lifetime, including nested
// loads from a resource resolver.
thread_local std::pmr::memory_resource* jsonResource = nullptr;

struct JsonPool {
    // Pool small JSON nodes. Let larger array buffers go straight to the upstream allocator.
    std::pmr::unsynchronized_pool_resource pool{std::pmr::pool_options{.largest_required_pool_block = 256}};
    std::pmr::memory_resource* previous = std::exchange(jsonResource, &pool);
    ~JsonPool() { jsonResource = previous; }
};

template <class T>
struct JsonAllocator {
    using value_type = T;
    std::pmr::memory_resource* resource = jsonResource;

    JsonAllocator() = default;
    template <class U>
    JsonAllocator(const JsonAllocator<U>& other) noexcept : resource(other.resource) {}

    T* allocate(size_t n) { return std::pmr::polymorphic_allocator<T>(resource).allocate(n); }
    void deallocate(T* p, size_t n) noexcept { std::pmr::polymorphic_allocator<T>(resource).deallocate(p, n); }

    template <class U>
    bool operator==(const JsonAllocator<U>& other) const noexcept { return resource == other.resource; }
};

using json = nlohmann::basic_json<std::map, std::vector, std::string, bool, int64_t, uint64_t, double, JsonAllocator>;

inline static std::string toLower(const std::string& str) {
    std::string r;
    r.reserve(str.size());
    for (int i = 0; i < str.size(); ++ i)
        r += std::tolower(str[i]);
    return r;
}

class Reader {
   public:
    Reader(Scene* scene, std::istream& stream, resource_resolver_t resolver, MorphMode mode, bool flipCoordinates=true) :
        scene(scene), resolver(resolver), morphMode(mode), flipCoordinates(flipCoordinates) {
        if (stream.peek() == 'g')
            readGlb(stream);
        else
            this->document = json::parse(stream);
    }

    union CharOrUint {
        char chars[4];
        uint32_t value;
    };

    void readGlb(std::istream& stream) {
        CharOrUint token;
        stream.read(token.chars, 4);
        if (token.value != 0x46546C67)
            throw std::runtime_error("unrecognized file format");
        stream.read(token.chars, 4); // version
        stream.read(token.chars, 4);
        auto totalLength = token.value;
        stream.read(token.chars, 4);
        auto jsonLength = token.value;
        stream.read(token.chars, 4);
        if (token.value != 0x4E4F534A)
            throw std::runtime_error("unrecognized file format");
        std::string jsonText;
        jsonText.resize(jsonLength);
        stream.read(jsonText.data(), jsonLength);
        if (totalLength - jsonLength > 20) {
            stream.read(token.chars, 4);
            auto binaryLength = token.value;
            stream.read(token.chars, 4);
            if (token.value != 0x004E4942)
                throw std::runtime_error("unrecognized file format");
            std::istreambuf_iterator<char> start(stream), end;
            auto res = scene->resources.add(start, end);
            buffers.push_back(res);
        }
        this->document = json::parse(jsonText);
    }

    SceneNode* buildGraph() {
        readBuffers();
        readVertexAttributes();
        readImages();
        readTextures();
        readMaterials();
        readMeshes();
        readSkins();
        readAnimations();
        readNodes();
        for (const auto& it : document["scenes"]) {
            auto node = scene->add<Container>();
            node->name = it.contains("name") ? std::string(it["name"]) : std::string();
            if (it.contains("nodes")) {
                for (size_t ci : it["nodes"])
                    node->add(nodes.at(ci));
            }
            publishAnimations(*node);
            return node;
        }
        return nullptr;
    }

    void readBuffers() {
        for (const auto& buf : document["buffers"]) {
            if (!buf.contains("uri"))
                continue; // GLB first buffer is pre-defined
            const auto& uri = buf.at("uri").get_ref<const std::string&>();
            if (uri.compare(0, 5, "data:") == 0) {
                auto content = decode_data_uri(uri);
                auto res = scene->resources.add(content.begin(), content.end());
                buffers.push_back(res);
            } else {
                auto file = resolver(uri, binary);
                std::istreambuf_iterator<char> start(*file), end;
                auto res = scene->resources.add(start, end);
                buffers.push_back(res);
            }
        }
    }

    void readImages() {
        if (!document.contains("images"))
            return;
        for (const auto& img : document["images"]) {
            if (img.contains("uri")) {
                const auto& uri = img.at("uri").get_ref<const std::string&>();
                if (uri.compare(0, 5, "data:") == 0) {
                    auto content = decode_data_uri(uri);
                    auto res = scene->resources.add(content.begin(), content.end());
                    images.push_back(res);
                } else {
                    auto file = resolver(uri, binary);
                    std::istreambuf_iterator<char> start(*file), end;
                    auto res = scene->resources.add(start, end);
                    images.push_back(res);
                }
            } else if (img.contains("bufferView")) {
                int i = img["bufferView"];
                const auto& bv = document.at("bufferViews").at(i);
                int bufidx = bv.at("buffer");
                int byteofs = bv.at("byteOffset");
                int bytelen = bv.at("byteLength");
                if (byteofs == 0)
                    images.push_back(buffers[bufidx]);
                else
                    images.push_back(scene->resources.addView(buffers[bufidx], byteofs, bytelen));
            } else {
                throw std::logic_error("unrecognized image node: " + img.dump());
            }
        }
    }

    void readTextures() {
        for (const auto& t : document["textures"]) {
            if (t.contains("source")) {
                auto res = images[t["source"]];
                auto node = scene->add<Texture>(res);
                textures.push_back(node);
            }
        }
    }

    void readMaterials() {
        const json defaults;
        for (const auto& m : document["materials"]) {
            auto node = scene->add<Material>(getOpaqueTechnique());
            // pbrMetallicRoughness
            const auto& p = m.contains("pbrMetallicRoughness") ? m["pbrMetallicRoughness"] : defaults;
            if (p.contains("baseColorFactor"))
                node->setParam<RGBA>("baseColorFactor", readRGBA(p["baseColorFactor"]));
            else
                node->setParam<RGBA>("baseColorFactor", RGBA(1));
            if (p.contains("metallicFactor"))
                node->setParam<float>("metallicFactor", p["metallicFactor"]);
            if (p.contains("roughnessFactor"))
                node->setParam<float>("roughnessFactor", p["roughnessFactor"]);
            if (p.contains("baseColorTexture")) {
                const auto& texture = p["baseColorTexture"];
                if (texture.contains("texCoord"))
                    node->setParam<int>("baseColorTextureUV", texture["texCoord"]);
                node->bindTexture("baseColorTexture", textures.at(texture.at("index").get<size_t>()));
            }
            if (p.contains("metallicRoughnessTexture")) {
                const auto& texture = p["metallicRoughnessTexture"];
                if (texture.contains("texCoord"))
                    node->setParam<int>("metallicRoughnessTextureUV", texture["texCoord"]);
                node->bindTexture("metallicRoughnessTexture", textures.at(texture.at("index").get<size_t>()));
            }
#if false
            // normal texture and emissive factor
            if (m.contains("normalTexture")) {
                if (m["normalTexture"].contains("texCoord"))
                    pbr.normalTextureUV = m["normalTexture"]["texCoord"];
                pbr.normalTexture = TextureName::normal;
                node->setTexture("normal", textures[m["normalTexture"]["index"]]);
            }
            if (m.contains("emissiveFactor"))
                pbr.emissive = readRGB(m["emissiveFactor"]);

            node->set(pbr);

            // KHR_materials_transmission
            if (m.contains("KHR_materials_transmission")) {
                p = m["KHR_materials_transmission"];
                TransmissiveMaterial tr {};
                tr.transmission = p["transmissionFactor"];
                if (p.contains("transmissionTexture")) {
                    if (p["transmissionTexture"].contains("texCoord"))
                        tr.transmissionTextureUV = p["transmissionTexture"]["texCoord"];
                    tr.transmissionTexture = TextureName::transmission;
                    node->setTexture("transmission", textures[p["transmissionTexture"]["index"]]);
                }
                node->set(tr);
            }
#endif
            materials.push_back(node);
        }
    }

    RGBA readRGBA(const json& node) {
        return RGBA { node[0], node[1], node[2], node[3] };
    }

    RGB readRGB(const json& node) {
        return RGB { node[0], node[1], node[2] };
    }

    glm::mat4 convertBasis(const glm::mat4& matrix) const {
        const glm::mat4 basis(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
        return flipCoordinates ? basis * matrix * glm::transpose(basis) : matrix;
    }

    template <size_t N>
    static std::array<float, N> copyFloats(const float* data) {
        std::array<float, N> values;
        std::copy_n(data, N, values.begin());
        return values;
    }

    glm::mat4 nodeLocal(const json& node) const {
        if (node.contains("matrix")) {
            const auto values = node["matrix"].get<Skin::Matrix>();
            return convertBasis(glm::make_mat4(values.data()));
        }
        const auto t = node.value("translation", std::array<float, 3>{});
        const auto q = node.value("rotation", std::array<float, 4>{0, 0, 0, 1});
        const auto s = node.value("scale", std::array<float, 3>{1, 1, 1});
        return convertBasis(glm::translate(glm::mat4(1), glm::make_vec3(t.data())) *
                            glm::mat4_cast(glm::quat(q[3], q[0], q[1], q[2])) *
                            glm::scale(glm::mat4(1), glm::make_vec3(s.data())));
    }

    void readSkins() {
        if (!document.contains("nodes"))
            return;
        const auto& sourceNodes = document.at("nodes");
        parents.assign(sourceNodes.size(), -1);
        for (size_t i = 0; i < sourceNodes.size(); ++i) {
            locals.push_back(nodeLocal(sourceNodes[i]));
            if (sourceNodes[i].contains("children"))
                for (int child : sourceNodes[i]["children"]) {
                    if (parents.at(child) >= 0)
                        throw std::runtime_error("glTF node has more than one parent");
                    parents[child] = i;
                }
        }
        for (const auto& item : document["skins"]) {
            const auto ids = item.at("joints").get<std::vector<int>>();
            std::unordered_map<int, int> palette;
            for (size_t i = 0; i < ids.size(); ++i)
                if (!palette.emplace(ids[i], i).second)
                    throw std::runtime_error("glTF skin contains a duplicate joint");
            std::vector<Skin::Matrix> inverseBinds;
            if (item.contains("inverseBindMatrices")) {
                inverseBinds = readInverseBinds(item["inverseBindMatrices"]);
                if (inverseBinds.size() < ids.size())
                    throw std::runtime_error("glTF skin has too few inverse bind matrices");
            }
            auto& skin = skins.emplace_back();
            skinJoints.push_back(ids);
            for (size_t i = 0; i < ids.size(); ++i) {
                const auto id = ids[i];
                auto& joint = skin.joints.emplace_back();
                joint.name = sourceNodes.at(id).value("name", std::string{});
                glm::vec3 t, s, skew;
                glm::vec4 perspective;
                glm::quat q;
                if (!glm::decompose(locals.at(id), s, q, t, skew, perspective))
                    throw std::runtime_error("cannot decompose the glTF joint's rest transform");
                joint.restPose = {copyFloats<3>(glm::value_ptr(t)), {q.x, q.y, q.z, q.w},
                                  copyFloats<3>(glm::value_ptr(s))};
                auto prefix = glm::mat4(1);
                auto parent = parents[id];
                size_t depth = 0;
                for (; parent >= 0 && !palette.contains(parent); parent = parents[parent]) {
                    if (++depth > parents.size())
                        throw std::runtime_error("cycle in a glTF skin hierarchy");
                    prefix = locals[parent] * prefix;
                }
                if (parent >= 0)
                    joint.parent = palette.at(parent);
                joint.parentTransform = copyFloats<16>(glm::value_ptr(prefix));
                if (!inverseBinds.empty())
                    joint.inverseBind = inverseBinds[i];
            }
        }
    }

    // Read an accessor without modifying the source buffer. Different semantics can alias its bytes.
    std::vector<char> denseAccessor(const json& acc) {
        const auto count = acc.at("count").get<size_t>();
        const size_t width = typeToSize(acc.at("type").get_ref<const std::string&>()) * dtype_size(componentTypeToDType(acc.at("componentType")));
        if (count == 0 || count > std::vector<char>().max_size() / width)
            throw std::runtime_error("invalid glTF accessor size");
        std::vector<char> result(count * width);
        auto rows = [&](const json& part, size_t n, size_t bytes, auto consume) {
            const auto& bv = document.at("bufferViews").at(part.at("bufferView").get<size_t>());
            const auto source = scene->resources[buffers.at(bv.at("buffer").get<size_t>())];
            const auto base = bv.value("byteOffset", size_t{}), length = bv.at("byteLength").get<size_t>();
            const auto offset = part.value("byteOffset", size_t{}), stride = bv.value("byteStride", bytes);
            if (base > source.size || length > source.size - base || offset > length || stride < bytes ||
                (n && (bytes > length - offset || n - 1 > (length - offset - bytes) / stride)))
                throw std::runtime_error("glTF accessor exceeds its buffer view");
            for (size_t i = 0; i < n; ++i)
                consume(i, source.data + base + offset + i * stride);
        };
        if (acc.contains("bufferView"))
            rows(acc, count, width, [&](size_t i, const char* data) {
                std::memcpy(result.data() + i * width, data, width);
            });
        if (acc.contains("sparse")) {
            const auto& sparse = acc.at("sparse");
            const auto n = sparse.at("count").get<size_t>();
            if (n == 0 || n > count) throw std::runtime_error("invalid glTF sparse count");
            const auto& indices = sparse.at("indices");
            const int type = indices.at("componentType");
            if (type != 5121 && type != 5123 && type != 5125)
                throw std::runtime_error("invalid glTF sparse index type");
            const auto bytes = dtype_size(componentTypeToDType(type));
            std::vector<uint32_t> index(n);
            rows(indices, n, bytes, [&](size_t i, const char* data) {
                std::memcpy(&index[i], data, bytes);
                if (index[i] >= count || (i && index[i] <= index[i-1]))
                    throw std::runtime_error("invalid glTF sparse index");
            });
            rows(sparse.at("values"), n, width, [&](size_t i, const char* data) {
                std::memcpy(result.data() + index[i] * width, data, width);
            });
        }
        return result;
    }

    std::vector<float> readFloats(size_t idx, size_t components) {
        const auto& acc = document.at("accessors").at(idx);
        if (size_t(typeToSize(acc.at("type").get_ref<const std::string&>())) != components)
            throw std::runtime_error("glTF accessor has the wrong element type");
        const int componentType = acc.at("componentType");
        if (componentType != 5126 && !acc.value("normalized", false))
            throw std::runtime_error("glTF accessor must be float or normalized integers");
        const auto bytes = denseAccessor(acc);
        const size_t size = dtype_size(componentTypeToDType(componentType));
        std::vector<float> values(bytes.size() / size);
        for (size_t i = 0; i < values.size(); ++i) {
            const char* data = bytes.data() + i * size;
            auto read = [data]<typename T>(T) {
                T value;
                std::memcpy(&value, data, sizeof(T));
                return value;
            };
            float& value = values[i];
            switch (componentType) {
                case 5126: value = read(float{}); break;
                case 5120: value = std::max(read(int8_t{}) / 127.0f, -1.0f); break;
                case 5121: value = read(uint8_t{}) / 255.0f; break;
                case 5122: value = std::max(read(int16_t{}) / 32767.0f, -1.0f); break;
                case 5123: value = read(uint16_t{}) / 65535.0f; break;
                default: throw std::runtime_error("glTF animation data has an unsupported component type");
            }
        }
        return values;
    }

    struct Channel {
        enum Path { translation, rotation, scale, weights } path;
        size_t weightCount = 0;
        enum Interpolation { step, linear, cubic } interpolation;
        std::vector<float> times;
        std::vector<float> values; // cubic splines hold in-tangent, value, out-tangent for each key

        size_t components() const { return path == weights ? weightCount : path == rotation ? 4 : 3; }

        // The channel's value at a time, held constant outside its keys.
        std::vector<float> sample(float time) const {
            const size_t n = components();
            const size_t stride = interpolation == cubic ? 3 * n : n;
            const size_t center = interpolation == cubic ? n : 0;
            std::vector<float> result(n);
            auto copy = [&](size_t key) {
                std::copy_n(values.begin() + key * stride + center, n, result.begin());
                return result;
            };
            if (time <= times.front()) return copy(0);
            if (time >= times.back()) return copy(times.size() - 1);
            const size_t k = std::upper_bound(times.begin(), times.end(), time) - times.begin() - 1;
            const float dt = times[k + 1] - times[k];
            const float u = (time - times[k]) / dt;
            if (interpolation == step || u <= 0) return copy(k);
            const float* a = values.data() + k * stride;
            const float* b = values.data() + (k + 1) * stride;
            if (interpolation == cubic) {
                const float u2 = u * u, u3 = u2 * u;
                for (size_t c = 0; c < n; ++c)
                    result[c] = (2 * u3 - 3 * u2 + 1) * a[n + c] + (u3 - 2 * u2 + u) * dt * a[2 * n + c] +
                                (-2 * u3 + 3 * u2) * b[n + c] + (u3 - u2) * dt * b[c];
            } else if (path == rotation) {
                const auto q = glm::slerp(glm::quat(a[3], a[0], a[1], a[2]), glm::quat(b[3], b[0], b[1], b[2]), u);
                result = {q.x, q.y, q.z, q.w};
            } else {
                for (size_t c = 0; c < n; ++c) result[c] = a[c] + u * (b[c] - a[c]);
            }
            return result;
        }
    };

    struct ImportedAnimation {
        std::string name;
        double duration = 0;
        std::map<int, std::vector<Channel>> channels;
        std::map<int, Channel> weights;
    };

    static JointPose sourcePose(const json& node) {
        return {node.value("translation", std::array<float, 3>{}),
                node.value("rotation", std::array<float, 4>{0, 0, 0, 1}),
                node.value("scale", std::array<float, 3>{1, 1, 1})};
    }

    static JointPose sampleChannels(JointPose pose, std::span<const Channel> channels, float time, bool flip) {
        for (const auto& channel : channels) {
            const auto value = channel.sample(time);
            if (channel.path == Channel::translation) std::copy_n(value.begin(), 3, pose.translation.begin());
            else if (channel.path == Channel::rotation) std::copy_n(value.begin(), 4, pose.rotation.begin());
            else std::copy_n(value.begin(), 3, pose.scale.begin());
        }
        return convertPose(pose.translation, pose.rotation, pose.scale, flip);
    }

    // Keep the original channels for scene clips and provide the existing skin pose snapshots.
    void readAnimations() {
        if (!document.contains("animations")) return;
        const auto& sourceNodes = document.at("nodes");
        std::vector<std::vector<Skin::Pose>> skinPoses(skins.size());
        size_t animationIndex = 0;
        for (const auto& animation : document["animations"]) {
            ImportedAnimation clip{.name = animation.value("name", "animation" + std::to_string(animationIndex++))};
            const auto& samplers = animation.at("samplers");
            auto& nodeChannels = clip.channels;
            for (const auto& item : animation.at("channels")) {
                const auto& target = item.at("target");
                if (!target.contains("node")) continue;
                const auto path = target.at("path").get<std::string>();
                Channel channel;
                if (path == "translation") channel.path = Channel::translation;
                else if (path == "rotation") channel.path = Channel::rotation;
                else if (path == "scale") channel.path = Channel::scale;
                else if (path == "weights" && morphMode == MorphMode::retain) {
                    channel.path = Channel::weights;
                    const auto& node = sourceNodes.at(target.at("node").get<size_t>());
                    channel.weightCount = meshMorphs.at(node.at("mesh").get<size_t>()).weights.size();
                    if (!channel.weightCount) throw std::runtime_error("glTF weights track has no morph targets");
                } else continue;
                const auto& sampler = samplers.at(item.at("sampler").get<size_t>());
                const auto interpolation = sampler.value("interpolation", std::string("LINEAR"));
                if (interpolation == "STEP") channel.interpolation = Channel::step;
                else if (interpolation == "LINEAR") channel.interpolation = Channel::linear;
                else if (interpolation == "CUBICSPLINE") channel.interpolation = Channel::cubic;
                else throw std::runtime_error("unknown glTF interpolation " + interpolation);
                channel.times = readFloats(sampler.at("input"), 1);
                channel.values = readFloats(sampler.at("output"), channel.path == Channel::weights ? 1 : channel.components());
                const size_t perKey = (channel.interpolation == Channel::cubic ? 3 : 1) * channel.components();
                if (channel.times.empty() || channel.values.size() != channel.times.size() * perKey)
                    throw std::runtime_error("glTF animation sampler has mismatched input and output");
                if (channel.times.front() < 0 ||
                    !std::ranges::all_of(channel.times, [](float t) { return std::isfinite(t); }) ||
                    std::ranges::adjacent_find(channel.times, std::ranges::greater_equal{}) != channel.times.end())
                    throw std::runtime_error("glTF animation times must be finite, nonnegative and strictly increasing");
                const int node = target.at("node");
                clip.duration = std::max(clip.duration, double(channel.times.back()));
                if (channel.path == Channel::weights) {
                    if (!clip.weights.emplace(node, std::move(channel)).second)
                        throw std::runtime_error("duplicate glTF weights track");
                    continue;
                }
                if (sourceNodes.at(node).contains("matrix"))
                    throw std::runtime_error("a glTF animation target must use local translation, rotation and scale");
                animatedNodes.insert(node);
                nodeChannels[node].push_back(std::move(channel));
            }
            for (size_t s = 0; s < skins.size(); ++s) {
                const auto& ids = skinJoints[s];
                std::vector<float> times;
                for (const auto id : ids)
                    if (const auto found = nodeChannels.find(id); found != nodeChannels.end())
                        for (const auto& channel : found->second)
                            times.insert(times.end(), channel.times.begin(), channel.times.end());
                if (times.empty()) continue;
                std::ranges::sort(times);
                times.erase(std::unique(times.begin(), times.end(), [](float a, float b) { return b - a < 1e-5f; }),
                            times.end());
                for (const float time : times) {
                    auto& pose = skinPoses[s].emplace_back();
                    pose.name = clip.name;
                    pose.time = time - times.front();
                    pose.animated.assign(ids.size(), false);
                    for (size_t j = 0; j < ids.size(); ++j) {
                        const auto found = nodeChannels.find(ids[j]);
                        if (found == nodeChannels.end()) {
                            pose.joints.push_back(skins[s].joints[j].restPose);
                            continue;
                        }
                        pose.animated[j] = true;
                        pose.joints.push_back(sampleChannels(sourcePose(sourceNodes.at(ids[j])), found->second,
                                                             time, flipCoordinates));
                    }
                }
            }
            animations.push_back(std::move(clip));
        }
        for (size_t s = 0; s < skins.size(); ++s)
            if (!skinPoses[s].empty())
                skins[s].poses = std::make_shared<const std::vector<Skin::Pose>>(std::move(skinPoses[s]));
    }

    void publishAnimations(const SceneNode& root) {
        for (auto& clip : animations) {
            std::vector<AnimationTrack> tracks;
            for (auto& [id, channels] : clip.channels) {
                tracks.push_back({nodeTransforms.at(id),
                    [base = sourcePose(document.at("nodes").at(id)), channels = std::move(channels),
                     flip = flipCoordinates](double time) {
                        return samplePose(sampleChannels(base, channels, static_cast<float>(time), flip));
                    }});
            }
            for (auto& [id, channel] : clip.weights)
                tracks.push_back({nodeMorphs.at(id), [channel = std::move(channel)](double time) {
                    return AnimationSample{.weights = channel.sample(static_cast<float>(time))};
                }});
            AnimationImport::add(*scene, root, std::move(clip.name), clip.duration, std::move(tracks));
        }
    }

    // A glTF translation, rotation and scale as a joint pose in the scene's basis (see convertBasis).
    static JointPose convertPose(const std::array<float, 3>& t, const std::array<float, 4>& q,
                                 const std::array<float, 3>& s, bool flip) {
        auto rotation = glm::quat(q[3], q[0], q[1], q[2]);
        rotation = glm::dot(rotation, rotation) > 0 ? glm::normalize(rotation) : glm::quat(1, 0, 0, 0);
        if (!flip) return {t, {rotation.x, rotation.y, rotation.z, rotation.w}, s};
        // convertBasis conjugates by a quarter turn about x, taking y to z and z to -y.
        const auto basis = glm::angleAxis(glm::half_pi<float>(), glm::vec3(1, 0, 0));
        rotation = glm::normalize(basis * rotation * glm::conjugate(basis));
        return {{t[0], -t[2], t[1]}, {rotation.x, rotation.y, rotation.z, rotation.w}, {s[0], s[2], s[1]}};
    }

    std::vector<const Transform*> animationPath(int first, int stop = -1) const {
        std::vector<const Transform*> path;
        size_t depth = 0;
        for (int i = first; i >= 0 && i != stop; i = parents.at(i)) {
            if (++depth > parents.size())
                throw std::runtime_error("cycle in a glTF animation hierarchy");
            if (auto* transform = nodeTransforms.at(i))
                path.push_back(transform);
        }
        std::ranges::reverse(path);
        return path;
    }

    void bindAnimationHierarchy(Skin& skin, size_t skinIndex, int mesh) const {
        if (animations.empty())
            return;
        auto binding = std::make_shared<SkinAnimationBinding>();
        const auto& joints = skinJoints.at(skinIndex);
        for (size_t j = 0; j < joints.size(); ++j) {
            const auto node = joints[j];
            const auto parent = skin.joints[j].parent;
            binding->joints.push_back(nodeTransforms.at(node));
            binding->parents.push_back(animationPath(parents.at(node), parent >= 0 ? joints.at(parent) : -1));
        }
        binding->mesh = animationPath(mesh);
        skin.animationBinding = std::move(binding);
    }

    void readNodes() {
        nodeTransforms.resize(document["nodes"].size());
        for (size_t i = 0; i < nodeTransforms.size(); ++i) {
            const auto& n = document["nodes"][i];
            if (n.contains("matrix") || n.contains("translation") || n.contains("rotation") ||
                n.contains("scale") || animatedNodes.contains(i)) {
                const auto local = locals.empty() ? nodeLocal(n) : locals.at(i);
                nodeTransforms[i] = scene->add<Transform>(glm::value_ptr(local));
            }
        }
        size_t nodeIndex = 0;
        for (const auto& n : document["nodes"]) {
            bool hasMesh = n.contains("mesh");
            bool hasCamera = n.contains("camera");
            bool hasSkin = n.contains("skin");
            bool hasWeights = n.contains("weights");
            bool hasChildren = n.contains("children") && n["children"].size() > 0;
            if (hasWeights && !hasMesh) throw std::runtime_error("glTF node weights require a mesh");
            std::vector<SceneNode*> states;
            std::vector<SceneNode*> actions;
            std::string name;
            if (n.contains("name")) name = n["name"];
            // A separate action scope keeps the camera on its own named node,
            // even if the mesh is shared or the node has no other actions.
            if (hasCamera) actions.push_back(scene->add<Parallel>());
            if (auto* transform = nodeTransforms[nodeIndex])
                states.push_back(transform);
            if (hasSkin && !hasMesh)
                throw std::runtime_error("glTF skin requires a mesh");
            if (hasMesh) {
                const auto index = n["mesh"].get<size_t>();
                auto morph = meshMorphs.at(index);
                if (hasWeights) {
                    const auto values = n.at("weights").get<std::vector<float>>();
                    if (values.size() != morph.weights.size())
                        throw std::runtime_error("glTF node weight count differs from its mesh");
                    morph.weights = values;
                }
                auto* mesh = meshes.at(index);
                if (morphMode == MorphMode::bake && morph.weights != meshMorphs[index].weights) {
                    auto [it, inserted] = bakedMeshes.try_emplace({index, morph.weights});
                    if (inserted) it->second = readMesh(document.at("meshes").at(index), morph.weights);
                    mesh = it->second;
                }
                Apply* scope = nullptr;
                if (morphMode == MorphMode::retain && !morph.weights.empty()) {
                    scope = scene->add<Apply>();
                    scope->setMorph(std::make_shared<MorphWeights>(std::move(morph)));
                    nodeMorphs.emplace(nodeIndex, scope);
                }
                if (hasSkin) {
                    const auto skinIndex = n["skin"].get<size_t>();
                    auto skin = std::make_shared<Skin>(skins.at(skinIndex));
                    bindAnimationHierarchy(*skin, skinIndex, nodeIndex);
                    glm::mat4 meshToScene(1);
                    size_t depth = 0;
                    for (int current = nodeIndex; current >= 0; current = parents.at(current)) {
                        if (++depth > parents.size())
                            throw std::runtime_error("cycle in a glTF mesh hierarchy");
                        meshToScene = locals.at(current) * meshToScene;
                    }
                    if (glm::determinant(meshToScene) == 0)
                        throw std::runtime_error("glTF skinned mesh transform is singular");
                    const auto sceneToMesh = glm::inverse(meshToScene);
                    skin->sceneToMesh = copyFloats<16>(glm::value_ptr(sceneToMesh));
                    if (!scope) scope = scene->add<Apply>();
                    scope->setSkin(std::move(skin));
                }
                actions.push_back(scope ? scope->then(mesh) : mesh);
            }
            if (hasChildren) {
                auto cc = scene->add<Parallel>();
                cc->name = "children";
                actions.push_back(cc);
            }
            if (states.size() > 0 && actions.size() > 0) {
                auto n = scene->add<Apply>();
                for (auto s : states) n->set(s);
                for (auto a : actions) n->then(a);
                n->name = name;
                nodes.push_back(n);
            } else if (states.size() > 0) {
                if (states.size() == 1) {
                    states[0]->name = name;
                    nodes.push_back(states[0]);
                } else  { // unusual case...
                    auto n = scene->add<Container>(states);
                    n->name = name;
                    nodes.push_back(n);
                }
            } else {
                if (actions.size() == 1) {
                    actions[0]->name = name;
                    nodes.push_back(actions[0]);
                } else {
                    auto n = scene->add<Parallel>(actions);
                    n->name = name;
                    nodes.push_back(n);
                }
            }
            if (hasCamera) {
                const auto& source = document.at("cameras").at(n.at("camera").get<size_t>());
                auto camera = std::make_unique<ImportedCamera>();
                camera->path = animationPath(nodeIndex);
                camera->name = source.value("name", name);
                const auto kind = source.at("type").get<std::string>();
                const auto& lens = source.at(kind);
                camera->znear = lens.at("znear");
                if (lens.contains("zfar")) camera->zfar = lens.at("zfar").get<float>();
                if (kind == "orthographic") {
                    camera->orthographic = true;
                    camera->xmag = lens.at("xmag");
                    camera->ymag = lens.at("ymag");
                } else if (kind == "perspective") {
                    camera->yfov = lens.at("yfov");
                    if (lens.contains("aspectRatio")) camera->aspectRatio = lens.at("aspectRatio").get<float>();
                } else throw std::runtime_error("unknown glTF camera projection");
                nodes.back()->camera = std::move(camera);
            }
            ++nodeIndex;
        }
        auto it = nodes.begin();
        for (const auto& n : document["nodes"]) {
            if (n.contains("children") && n["children"].size() > 0) {
                SceneNode* sn = *it;
                auto cc = dynamic_cast<ContainerBase*>(sn);
                Parallel* children;
                if (cc->size() == 0)
                    children = dynamic_cast<Parallel*>(cc);
                else
                    children = cc->child<Parallel>("children");
                for (size_t idx : n["children"])
                    children->add(nodes.at(idx));
            }
            ++it;
        }
    }

    void readVertexAttributes() {
        bool pos = false, norm = false, tan = false;
        int n_uv = 0, n_color = 0;
        for (const auto& mesh : document["meshes"]) {
            for (const auto& prim : mesh.at("primitives")) {
                for (const auto& a : prim.at("attributes").items()) {
                    if (a.key() == "POSITION") pos = true;
                    else if (a.key() == "NORMAL") norm = true;
                    else if (a.key() == "TANGENT") tan = true;
                    else if (a.key().starts_with("TEXCOORD"))
                        n_uv = std::max(n_uv, std::stoi(a.key().substr(9)) + 1);
                    else if (a.key().starts_with("COLOR"))
                        n_color = std::max(n_color, std::stoi(a.key().substr(6)) + 1);
                }
            }
        }
        if (pos) vertexAttrs.emplace_back(VertexParameter::position());
        if (norm) vertexAttrs.emplace_back(VertexParameter::normal());
        if (tan) vertexAttrs.emplace_back(VertexParameter::tangent());
        if (n_uv > 0) vertexAttrs.emplace_back(glArray<Vec2f>(n_uv), "texcoord");
        if (n_color > 0) vertexAttrs.emplace_back(glArray<Vec4f>(n_color), "color");
    }

    void readMeshes() {
        for (const auto& mesh : document["meshes"]) {
            const auto& primitives = mesh.at("primitives");
            const auto& first = primitives.at(0);
            const auto count = first.contains("targets") ? first["targets"].size() : 0;
            MorphWeights morph;
            morph.weights = mesh.value("weights", std::vector<float>(count));
            morph.names.resize(count);
            if (mesh.contains("extras") && mesh["extras"].contains("targetNames"))
                morph.names = mesh["extras"]["targetNames"].get<std::vector<std::string>>();
            if (morph.weights.size() != count || morph.names.size() != count)
                throw std::runtime_error("glTF mesh weights or names differ from target count");
            for (const auto& prim : primitives)
                if ((prim.contains("targets") ? prim["targets"].size() : 0) != count)
                    throw std::runtime_error("glTF primitives have different morph target counts");
            meshes.push_back(readMesh(mesh, morph.weights));
            meshMorphs.push_back(std::move(morph));
        }
    }

    SceneNode* readMesh(const json& mesh, const std::vector<float>& weights) {
        Container* container = mesh.at("primitives").size() > 1 ? scene->add<Container>() : nullptr;
        SceneNode* result = container;
        for (const auto& prim : mesh.at("primitives")) {
            auto* piece = readPrimitive(prim, weights);
            if (container) container->add(piece);
            else result = piece;
        }
        result->name = mesh.value("name", std::string{});
        return result;
    }

    // Rotate positions and directions from glTF to scene coordinates. A tangent's W is handedness.
    std::vector<float> readDirection(int index, size_t width) {
        const auto& acc = document.at("accessors").at(index);
        if (acc.at("componentType") != 5126 || acc.at("type") != (width == 3 ? "VEC3" : "VEC4"))
            throw std::runtime_error("invalid glTF mesh direction type");
        auto values = readFloats(index, width);
        if (flipCoordinates)
            for (size_t i = 0; i < values.size(); i += width) {
                std::swap(values[i + 1], values[i + 2]);
                values[i + 1] = -values[i + 1];
            }
        return values;
    }

    SceneNode* readPrimitive(const json& data, const std::vector<float>& weights) {
        std::vector<VertexData> vertexData;
        IndexData indexData{};
        std::vector<MorphTarget> targets(weights.size());
        const auto& attrs = data.at("attributes");
        const auto count = document.at("accessors").at(attrs.at("POSITION").get<size_t>()).at("count").get<size_t>();

        // Decode only the channels actually present. Keep their storage out of the material inputs.
        for (size_t slot = 0; slot < targets.size(); ++slot) {
            for (const auto& [name, index] : data.at("targets").at(slot).items()) {
                if (!attrs.contains(name)) throw std::runtime_error("glTF morph target lacks its base attribute");
                auto& target = targets[slot];
                auto* out = name == "POSITION" ? &target.positions : name == "NORMAL" ? &target.normals :
                            name == "TANGENT" ? &target.tangents : nullptr;
                if (!out) throw std::runtime_error("unsupported glTF morph attribute " + name);
                const auto delta = readDirection(index, 3);
                if (delta.size() / 3 != count)
                    throw std::runtime_error("glTF morph target differs from its base vertex count");
                out->reserve(count);
                for (size_t i = 0; i < delta.size(); i += 3)
                    out->emplace_back(delta[i], delta[i + 1], delta[i + 2]);
            }
        }
        std::vector<Vec3f> bakedNormals;
        std::map<std::string, resource_t> directions;
        for (const std::string name : {"POSITION", "NORMAL", "TANGENT"}) {
            if (!attrs.contains(name)) continue;
            const size_t width = name == "TANGENT" ? 4 : 3;
            auto values = readDirection(attrs.at(name), width);
            if (values.size() / width != count)
                throw std::runtime_error("glTF direction count differs from position count");
            if (!targets.empty() && morphMode == MorphMode::bake) {
                for (size_t v = 0; v < count; ++v) {
                    float* base = values.data() + v * width;
                    Vec3f value{base[0], base[1], base[2]};
                    for (size_t t = 0; t < targets.size(); ++t) {
                        const auto& delta = name == "POSITION" ? targets[t].positions :
                                            name == "NORMAL" ? targets[t].normals : targets[t].tangents;
                        if (!delta.empty()) value += weights[t] * delta[v];
                    }
                    if (name == "TANGENT" && !bakedNormals.empty())
                        value -= bakedNormals[v] * linalg::dot(value, bakedNormals[v]);
                    if (name != "POSITION") value = value.normalized();
                    if (name == "NORMAL") bakedNormals.push_back(value);
                    std::copy_n(&value.x, 3, base);
                }
            }
            directions.emplace(name, scene->resources.add(values.begin(), values.end()));
        }
        for (const auto& [name, accessor] : attrs.items()) {
            const auto& acc = document.at("accessors").at(accessor.get<size_t>());
            auto& vd = vertexData.emplace_back();
            vd.type = {componentTypeToDType(acc.at("componentType")),
                       size_t(typeToSize(acc.at("type").get_ref<const std::string&>()))};
            vd.count = acc.at("count");
            vd.stride = dtype_size(vd.type);
            vd.byteOffset = 0;
            if (const auto found = directions.find(name); found != directions.end()) {
                vd.resource = found->second;
            } else if (acc.contains("sparse") || !acc.contains("bufferView")) {
                const auto bytes = denseAccessor(acc);
                vd.resource = scene->resources.add(bytes.begin(), bytes.end());
            } else {
                const auto& bv = document.at("bufferViews").at(acc["bufferView"].get<size_t>());
                vd.resource = buffers.at(bv.at("buffer").get<size_t>());
                vd.byteOffset = bv.value("byteOffset", size_t{}) + acc.value("byteOffset", size_t{});
                vd.stride = bv.value("byteStride", vd.stride);
            }
            vd.name = toLower(name);
            if (vd.name.starts_with("texcoord_"))
                vd.name = "texcoord[" + vd.name.substr(9) + "]";
            if (vd.name.starts_with("color_"))
                vd.name = "color[" + vd.name.substr(6) + "]";
            if (vd.name.starts_with("joints_"))
                vd.name = "joints[" + vd.name.substr(7) + "]";
            if (vd.name.starts_with("weights_"))
                vd.name = "weights[" + vd.name.substr(8) + "]";
        }
        if (morphMode == MorphMode::bake) targets.clear();
        PrimitiveTopology topology = PrimitiveTopology::TRIANGLE_LIST;
        if (data.contains("mode"))
            topology = modeToTopology(data["mode"]);
        if (data.contains("indices")) {
            const auto& acc = document.at("accessors").at(data.at("indices").get<size_t>());
            const auto& bv = document.at("bufferViews").at(acc.at("bufferView").get<size_t>());
            auto dt = componentTypeToDType(acc.at("componentType"));
            indexData = {
                .dtype = dt,
                .resource = buffers.at(bv.at("buffer").get<size_t>()),
                .byteOffset = 0,
                .stride = hotfish::dtype_size(dt),
                .count = acc.at("count")
            };
            if (bv.contains("byteOffset"))
                indexData.byteOffset += (int)bv["byteOffset"];
            if (acc.contains("byteOffset"))
                indexData.byteOffset += (int)acc["byteOffset"];
        } else if (!weights.empty()) {
            // The renderer consumes indexed primitives. A non-indexed glTF uses consecutive vertices.
            std::vector<uint32_t> indices(count);
            std::iota(indices.begin(), indices.end(), 0u);
            indexData = {DType::uint32, scene->resources.add(indices.begin(), indices.end()), 0, sizeof(uint32_t), count};
        }
        SceneNode* result = scene->add<Mesh>(topology, std::move(vertexData), std::move(indexData), std::move(targets));
        if (data.contains("material"))
            result = scene->add<Apply>()->set(materials[data["material"]])->then(result);
        return result;
    }

    DType componentTypeToDType(int componentType) {
        switch (componentType) {
            case 5120: return hotfish::DType::int8;
            case 5121: return hotfish::DType::uint8;
            case 5122: return hotfish::DType::int16;
            case 5123: return hotfish::DType::uint16;
            case 5124: return hotfish::DType::int32;
            case 5125: return hotfish::DType::uint32;
            case 5126: return hotfish::DType::float32;
            default: throw std::runtime_error("invalid componentType");
        }
    }

    int typeToSize(std::string_view type) {
        if (type == "SCALAR")
            return 1;
        else if (type == "VEC2")
            return 2;
        else if (type == "VEC3")
            return 3;
        else if (type == "VEC4" || type == "MAT2")
            return 4;
        else if (type == "MAT3")
            return 9;
        else if (type == "MAT4")
            return 16;
        throw std::runtime_error("invalid data type");
    }

    std::vector<Skin::Matrix> readInverseBinds(size_t idx) {
        const auto& acc = document.at("accessors").at(idx);
        if (acc.at("type") != "MAT4" || acc.at("componentType") != 5126 || acc.contains("sparse"))
            throw std::runtime_error("expected a non-sparse float32 glTF inverse bind matrix accessor");
        const auto& bv = document.at("bufferViews").at(acc.at("bufferView").get<size_t>());
        const auto view = scene->resources[buffers.at(bv.at("buffer").get<size_t>())];
        const auto base = bv.value("byteOffset", size_t{0});
        const auto length = bv.at("byteLength").get<size_t>();
        const auto offset = acc.value("byteOffset", size_t{0});
        constexpr auto bytes = sizeof(Skin::Matrix);
        const auto stride = bv.value("byteStride", bytes);
        const auto count = acc.at("count").get<size_t>();
        if (base > view.size || length > view.size - base || offset > length || stride < bytes ||
            (count && (length - offset < bytes || count - 1 > (length - offset - bytes) / stride)))
            throw std::runtime_error("glTF inverse bind accessor exceeds its buffer view");
        std::vector<Skin::Matrix> matrices;
        for (size_t i = 0; i < count; ++i) {
            Skin::Matrix values;
            std::memcpy(values.data(), view.data + base + offset + i * stride, bytes);
            const auto converted = convertBasis(glm::make_mat4(values.data()));
            matrices.push_back(copyFloats<16>(glm::value_ptr(converted)));
        }
        return matrices;
    }

    static hotfish::PrimitiveTopology modeToTopology(int mode) {
        switch (mode) {
            case 0: return hotfish::PrimitiveTopology::POINT_LIST;
            case 1: return hotfish::PrimitiveTopology::LINE_LIST;
            case 2: throw std::runtime_error("line loops not supported");
            case 3: return hotfish::PrimitiveTopology::LINE_STRIP;
            case 4: return hotfish::PrimitiveTopology::TRIANGLE_LIST;
            case 5: return hotfish::PrimitiveTopology::TRIANGLE_STRIP;
            case 6: return hotfish::PrimitiveTopology::TRIANGLE_FAN;
            default: throw std::runtime_error("unrecognized topology mode");
        }
    }

    bool haveVertexAttr(std::string_view name) {
        for (auto& va : vertexAttrs)
            if (va.name == name) return true;
        return false;
    }

    class TeqMeta : public SceneMetadata {
    public:
        Technique* technique;
        TeqMeta(Technique* t): technique(t) {}
    };

    Technique* getOpaqueTechnique() {
        if (opaqueTechnique == nullptr) {
            pipeline.parameters.add<RGBA>("baseColorFactor");
            pipeline.parameters.add<float>("metallicFactor");
            pipeline.parameters.add<float>("roughnessFactor");
            pipeline.parameters.add<int>("baseColorTexture");
            pipeline.parameters.add<int>("metallicRoughnessTexture");
            pipeline.parameters.add<int>("baseColorTextureUV");
            pipeline.parameters.add<int>("metallicRoughnessTextureUV");
            pipeline.textureSlots.push_back("baseColorTexture");
            pipeline.textureSlots.push_back("metallicRoughnessTexture");
            std::string metaname = "teq:GLTF_opaque";
            bool texcoords = haveVertexAttr("texcoord");
            if (!texcoords) metaname += "_nouv";
            auto cur = scene->getMetadata<TeqMeta>(metaname);
            if (cur) return cur->technique;
            auto g = ShaderGraph();
            auto mrUv = texcoords ? 
                  g.lookup<Vec2f>(binding("texcoord"), binding("metallicRoughnessTextureUV"))
                : g.makeVec2(0, 0);
            auto mrTex = g.split(g.tex("metallicRoughnessTexture", mrUv));
            auto texUv = texcoords ?
                  g.lookup<Vec2f>(binding("texcoord"), binding("baseColorTextureUV"))
                : g.makeVec2(0, 0);
            g.frag(g.pbr(
                g.tex("baseColorTexture", texUv) * g.param<RGBA>("baseColorFactor"),
                g.pin(mrTex->b) * g.param<float>("metallicFactor"),
                g.pin(mrTex->g) * g.param<float>("roughnessFactor"),
                1.4f, 1.0f,
                binding("normal")
            ));
            
            auto def = g.compile(vertexAttrs);
            // auto tq = scene->add<Technique>(def, pipeline);
            auto tq = scene->add<Technique>();
            tq->configuration = pipeline;
            tq->vertexInputs = def.vertexInputs;
            for (auto& stg : def.stages) {
                auto bound = stg.bind(pipeline);
                try {
                    tq->setShader(ShaderType(stg.type), bound);
                } catch(const hotfish::ShaderCompileError& err) {
                    std::cerr << "Shader compile error in stage " << stg.type << ":" << std::endl;
                    std::cerr << err.what() << std::endl;
                    std::cerr << std::setfill('-') << std::setw(80) << '-' << std::endl;
                    std::cout << bound.glsl() << std::endl;
                    std::cerr << std::setfill('-') << std::setw(80) << '-' << std::endl;
                    std::cerr << def.dotGraph() << std::endl;
                    std::terminate();
                }
            }
            opaqueTechnique = tq;
            scene->setMetadata(metaname, std::make_unique<TeqMeta>(tq));
        }
        return opaqueTechnique;
    }

    Scene* scene;
    JsonPool jsonPool;
    json document;
    resource_resolver_t resolver;
    std::vector<resource_t> buffers;
    std::vector<resource_t> images;
    std::vector<Texture*> textures;
    std::vector<Material*> materials;
    std::vector<SceneNode*> meshes;
    std::vector<SceneNode*> nodes;
    std::vector<Transform*> nodeTransforms;
    std::set<int> animatedNodes;
    std::vector<ImportedAnimation> animations;
    std::vector<int> parents;
    std::vector<glm::mat4> locals;
    std::vector<Skin> skins;
    std::vector<std::vector<int>> skinJoints;
    std::vector<MorphWeights> meshMorphs;
    std::map<std::pair<size_t, std::vector<float>>, SceneNode*> bakedMeshes;
    std::map<int, Apply*> nodeMorphs;
    MorphMode morphMode;
    bool flipCoordinates;
    PipelineConfiguration pipeline = PipelineConfiguration::builtIn();
    VertexParameters vertexAttrs;
    Technique* opaqueTechnique = nullptr;
};

} // namespace

namespace hotfish {

HOTFISH_PUBLIC SceneNode* Scene::loadglTF(std::istream& stream, resource_resolver_t resolver) {
    return loadglTF(stream, std::move(resolver), MorphMode::bake);
}

HOTFISH_PUBLIC SceneNode* Scene::loadglTF(std::istream& stream, resource_resolver_t resolver, MorphMode mode) {
    Reader reader(this, stream, resolver, mode);
    return reader.buildGraph();
}

} // namespace hotfish
