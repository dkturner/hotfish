// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

#include "rendergraph.hpp"
#include <glm/gtc/packing.hpp>
#include <stb_image.h>
#include <bit>
#include <fstream>

namespace hotfish::scene {
namespace {
using glm::vec3;
constexpr float pi = std::numbers::pi_v<float>;
constexpr unsigned lutSize = 64;
using Pixels = std::vector<uint32_t>;

void append(Pixels& dst, vec3 color) {
    color = glm::clamp(color, 0.f, 65504.f);
    dst.push_back(glm::packHalf2x16({color.x, color.y}));
    dst.push_back(glm::packHalf2x16({color.z, 1.f}));
}

// Vulkan cube face order and orientation, Z up in world space.
vec3 direction(unsigned face, float u, float v) {
    const vec3 rays[] = {{1,-v,-u}, {-1,-v,u}, {u,1,v}, {u,-1,-v}, {u,-v,1}, {-u,-v,-1}};
    return glm::normalize(rays[face]);
}

struct Level {
    int width, height;
    const float* rgb;
    std::vector<float> storage;

    vec3 pixel(int x, int y) const {
        return glm::make_vec3((rgb ? rgb : storage.data()) + 3*(size_t(y)*width+x));
    }

    vec3 sample(float u, float v) const {
        float x = u*width - .5f, y = v*height - .5f;
        int i = int(std::floor(x)), j = int(std::floor(y));
        auto fetch = [&](int a, int b) {
            return pixel((a+width)%width, std::clamp(b, 0, height-1));
        };
        return glm::mix(glm::mix(fetch(i,j), fetch(i+1,j), x-i),
                        glm::mix(fetch(i,j+1), fetch(i+1,j+1), x-i), y-j);
    }
};

// Weight panorama rows by solid angle. A sample represents a larger region
// where the GGX density is low, particularly near very bright, small sources.
struct Panorama {
    std::vector<Level> levels;

    Panorama(int width, int height, const float* pixels) {
        levels.push_back({width, height, pixels, {}});
        while (width > 2 && height > 1) {
            const Level& prev = levels.back();
            width /= 2;
            height /= 2;
            Level next{width, height, nullptr, std::vector<float>(size_t(width)*height*3)};
            for (int j=0; j<height; ++j) {
                int top = int(int64_t(j)*prev.height/height);
                int bottom = int(int64_t(j+1)*prev.height/height);
                for (int i=0; i<width; ++i) {
                    vec3 sum(0);
                    float total = 0;
                    for (int y=top; y<bottom; ++y) {
                        float weight = std::sin(pi*(y+.5f)/prev.height);
                        for (int x=int(int64_t(i)*prev.width/width); x<int64_t(i+1)*prev.width/width; ++x) {
                            sum += weight*prev.pixel(x,y);
                            total += weight;
                        }
                    }
                    auto value = sum/total;
                    std::copy_n(glm::value_ptr(value), 3, next.storage.data()+3*(size_t(j)*width+i));
                }
            }
            levels.push_back(std::move(next));
        }
    }

    vec3 sample(vec3 ray, float area = 0) const {
        float u = .5f + std::atan2(ray.y,ray.x)/(2*pi);
        float v = std::acos(std::clamp(ray.z,-1.f,1.f))/pi;
        const auto& base = levels.front();
        if (area == 0) return base.sample(u,v);
        float pixelArea = 2*pi*pi*std::max(std::sin(pi*v), .01f) / base.width / base.height;
        float lod = std::clamp(.5f*std::log2(area/pixelArea), 0.f, float(levels.size()-1));
        auto i = size_t(lod);
        vec3 first = levels[i].sample(u,v);
        if (i+1 == levels.size()) return first;
        return glm::mix(first, levels[i+1].sample(u,v), lod-float(i));
    }
};

// Hammersley samples. Cosine weighting integrates irradiance divided by pi.
// For GGX the samples are microfacet half vectors with alpha = roughness squared.
std::vector<vec3> hemisphere(unsigned count, float roughness, bool diffuse = false) {
    std::vector<vec3> samples;
    float a = roughness * roughness;
    for (unsigned i = 0; i < count; ++i) {
        float y = 0;
        float bit = .5f;
        for (unsigned n = i; n; n >>= 1, bit *= .5f) y += (n & 1) * bit;
        float phi = 2*pi * i / count;
        float z = std::sqrt(diffuse ? 1-y : (1-y)/(1+(a*a-1)*y));
        float r = std::sqrt(std::max(0.f, 1-z*z));
        samples.emplace_back(std::cos(phi)*r, std::sin(phi)*r, z);
    }
    return samples;
}

void filter(Pixels& out, const Panorama& src, unsigned size, float roughness, bool diffuse) {
    struct Sample { vec3 direction; float area; };
    std::vector<Sample> samples;
    if (diffuse || roughness > 0) {
        const unsigned count = diffuse ? 256 : 128;
        const float a2 = roughness*roughness*roughness*roughness;
        for (auto h : hemisphere(count, roughness, diffuse)) {
            vec3 l = diffuse ? h : 2*h.z*h - vec3(0,0,1);
            if (l.z <= 0) continue;
            float d = 1 + h.z*h.z*(a2-1);
            float pdf = diffuse ? h.z/pi : a2/(4*pi*d*d);
            samples.push_back({l, 1.f/(count*pdf)});
        }
    }
    for (unsigned face = 0; face < 6; ++face)
        for (unsigned j = 0; j < size; ++j)
            for (unsigned i = 0; i < size; ++i) {
                vec3 n = direction(face, (2*i+1.f)/size-1, (2*j+1.f)/size-1);
                if (!diffuse && roughness == 0) {
                    append(out, src.sample(n));
                    continue;
                }
                vec3 t = glm::normalize(glm::cross(std::abs(n.z) < .99f ? vec3(0,0,1) : vec3(1,0,0), n));
                vec3 b = glm::cross(n,t), sum(0);
                float weight = 0;
                for (auto [l, area] : samples) {
                    float w = diffuse ? 1 : l.z;
                    sum += w * src.sample(l.x*t + l.y*b + l.z*n, area);
                    weight += w;
                }
                append(out, sum / weight);
            }
}

// Split Schlick Fresnel into a scale for F0 and a bias. Match the correlated
// Smith visibility term used for direct lighting in shaders.preamble.frag.
Pixels integrateBrdf() {
    Pixels result;
    for (unsigned j = 0; j < lutSize; ++j) {
        float r = (j+.5f)/lutSize, a2 = r*r*r*r;
        auto samples = hemisphere(256, r);
        for (unsigned i = 0; i < lutSize; ++i) {
            float nv = (i+.5f)/lutSize;
            vec3 v(std::sqrt(1-nv*nv), 0, nv), sum(0);
            for (auto h : samples) {
                float vh = glm::dot(v,h), nl = 2*vh*h.z-nv;
                if (nl <= 0) continue;
                auto smith = [a2](float x) { return std::sqrt(a2+(1-a2)*x*x); };
                float weight = 2*nl*vh / (h.z*(nl*smith(nv)+nv*smith(nl)));
                float f = std::pow(std::max(0.f,1-vh),5.f);
                sum += weight*vec3(1-f,f,0);
            }
            append(result, sum / float(samples.size()));
        }
    }
    return result;
}
} // namespace

struct Environment::Data {
    unsigned size;
    unsigned diffuseSize;
    unsigned levels;
    Pixels diffuse, specular;

    Data(const Panorama& src, unsigned resolution) : size(resolution), diffuseSize(std::min(32u, size)) {
        if (!std::has_single_bit(size) || size < 8 || size > 512)
            throw std::invalid_argument("environment resolution must be a power of two from 8 to 512");
        filter(diffuse, src, diffuseSize, 1, true);
        // Keep directional variation at maximum roughness, even at cube seams.
        levels = std::bit_width(size)-2;
        for (unsigned level = 0; level < levels; ++level)
            filter(specular, src, size >> level, float(level)/(levels-1), false);
    }
};

Environment::Environment(unsigned width, unsigned height, std::span<const float> rgb, unsigned resolution) {
    if (!width || !height || width > INT_MAX/2 || height > INT_MAX/2 || rgb.size() != size_t(width)*height*3 ||
        !std::ranges::all_of(rgb, [](float x) { return x >= 0 && std::isfinite(x); }))
        throw std::invalid_argument("expected width * height * 3 finite nonnegative radiance values");
    data = std::make_shared<Data>(Panorama{int(width), int(height), rgb.data()}, resolution);
}

Environment::Environment(const std::filesystem::path& path, unsigned resolution) {
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> bytes(std::istreambuf_iterator<char>{input}, {});
    if (bytes.empty() || bytes.size() > INT_MAX || !stbi_is_hdr_from_memory(bytes.data(), int(bytes.size())))
        throw std::invalid_argument("expected a Radiance HDR environment file");
    int w, h;
    std::unique_ptr<float, decltype(&stbi_image_free)> pixels(
        stbi_loadf_from_memory(bytes.data(), int(bytes.size()), &w, &h, nullptr, 3), stbi_image_free);
    if (!pixels) throw std::invalid_argument("could not decode HDR environment");
    data = std::make_shared<Data>(Panorama{w, h, pixels.get()}, resolution);
}

std::array<Image*, 3> Environment::upload(ResourceGroup& group) const {
    static const auto lut = integrateBrdf();
    auto load = [&](const Pixels& texels, unsigned size, unsigned levels, bool cube) {
        return group.loadImage({ImageFormat::RGBA_Float16, size, size, 1, cube ? 6u : 1u, levels, cube, true},
                               reinterpret_cast<const char*>(texels.data()));
    };
    return {load(data->diffuse, data->diffuseSize, 1, true),
            load(data->specular, data->size, data->levels, true),
            load(lut, lutSize, 1, false)};
}
} // namespace hotfish::scene
