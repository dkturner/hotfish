#include <hotfish/physics.hpp>
#include <hotfish/hotfish.hpp>
#include <hotfish/shadergraph.hpp>
#include <hotfish/scenegraph.hpp>
#include <hotfish/geometry.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

using namespace glm;
using namespace hotfish;
using namespace hotfish::shader;
using namespace hotfish::scene;
using namespace hotfish::geom;

class Graphics {
    using Time = typename std::chrono::high_resolution_clock::time_point;
    using Duration = typename std::chrono::high_resolution_clock::duration;
    using FloatSeconds = std::chrono::duration<float>;
    static constexpr int width = 40;
    static constexpr int height = 40;
    static constexpr int fstride = width + 1;
    static constexpr float dx = 2.0f / width;
    static constexpr int nphys = (width + 1) * (height + 1);
    static constexpr int ndraw = width * height;
    static constexpr int ntris = 2 * ndraw;
    static constexpr float dt_phys = 2.0f/1024;
    static constexpr float gsm = 190.0f;
    static constexpr float N_diss = 128;
    static constexpr float alpha_cloth = N_diss * N_diss / (19.7392f * dx * dx * gsm);
    static constexpr float alpha_rigid = alpha_cloth * 0.002f;
    static constexpr float r_ofs = 0.005f;
    static constexpr float t_ofs = r_ofs / 2;
    static constexpr float k_c = 800;
    static constexpr float k_cp = k_c/4*r_ofs*r_ofs;
    static constexpr float b_ofs = k_c/2*(r_ofs-t_ofs)*(r_ofs-t_ofs)+k_cp*(-5.99146f);//std::log(t_ofs);

    struct Jacobian {
        int coord_index;
        Vec3f grad;

        Jacobian() : coord_index(0), grad(0) {}
        Jacobian(int ci, Vec3f g) : coord_index(ci), grad(g) {}
    };

    enum class ConstraintType {
        Ball,
        Floor,
        XSpring,
        YSpring,
    };

    struct Constraint {
        float C;
        float lambda;
        float alpha_tilde;
        int jac_begin;
        int jac_end;
        int k;
        ConstraintType type;
    };

public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* bg;
    Drawable* model;
    Drawable* cloth;
    Animation* clothVertices;
    Animation* clothNormals;
    std::unique_ptr<TriangleMesh> clothGeom;
    std::vector<Vec3f> vel, acc, x0;
    std::vector<float> K, K_new;
    float K_total;
    std::vector<int> adj_tris;
    std::vector<Constraint> constraints;
    std::vector<Jacobian> jacobians;
    Time t0;
    float phys_t;

    std::unique_ptr<TriangleMesh> createCloth() {
        auto mesh = std::make_unique<TriangleMesh>();

        const int fstride = width + 1;  // verts per row
        const int nphys = (width + 1) * (height + 1);
        const int ndraw = width * height;  // number of quads

        mesh->vertices.resize(nphys);
        mesh->triangles.resize(2 * ndraw);

        adj_tris.resize(nphys);

        auto V = mesh->positions();
        auto N = mesh->vertices.addProperty<Vec3f>("normal").data();
        auto U = mesh->vertices.addProperty<Vec2f>("texcoord").data();
        auto tris = mesh->indices();

        // --- 1) Build grid vertices ---
        int i = 0;
        for (int y = 0; y <= height; ++y) {
            for (int x = 0; x <= width; ++x, ++i) {
                V[i] = Vec3f(float(2 * x - width) * dx * 0.5f, float(2 * y - height) * dx * 0.5f, 2.0f);
                N[i] = Vec3f(0, 0, 1);
                U[i] = Vec2f(float(x) / width, float(y) / height);
                adj_tris[i] = 0;
            }
        }

        // --- 2) Build 2 triangles per quad ---
        int k = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int tl = y * fstride + x;  // top-left
                int tr = tl + 1;           // top-right
                int bl = tl + fstride;     // bottom-left
                int br = bl + 1;           // bottom-right

                // Choose a consistent diagonal; this one generally works well:
                // (tl, bl, tr) and (tr, bl, br)
                tris[k++] = {tl, tr, bl};
                tris[k++] = {tr, br, bl};
            }
        }
        for (int t = 0; t < ntris; ++t) {
            auto [p, q, r] = tris[t];
            ++adj_tris[p];
            ++adj_tris[q];
            ++adj_tris[r];
        }

        // --- 3) Physics state for the grid vertices only ---
        vel = std::vector<Vec3f>(nphys, Vec3f(0));
        acc = std::vector<Vec3f>(nphys, Vec3f(0));
        x0 = std::vector<Vec3f>(nphys, Vec3f(0));
        K = std::vector<float>(nphys, 0.0f);
        K_new = std::vector<float>(nphys, 0.0f);
        K_total = 0.0f;

        return mesh;
    }

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        auto riggedModel = scene->loadBlender("basic-male-cc.blend");
        auto skybox = scene->add<Horizon>(scene->builtinTechnique("skybox"));
        this->clothGeom = createCloth();
        auto clothMesh = scene->add<Mesh>(std::make_unique<TriangleMesh>(*clothGeom.get()));
        auto material = scene->add<Material>(scene->builtinTechnique("wireframe"));/*,
                def<RGBA>("baseColorFactor") <= RGBA(0.7f, 0.8f, 0.9f, 1.0f))
                ->bindTexture("baseColorTexture", "dragon.jpg");*/
        auto clothNode = scene->add<Apply>("Cloth")
            ->set(material)
            ->then(clothMesh);
        auto rgb = scene->addRenderer();
        auto [bg_id, model_id, cloth_id] = rgb->addDrawables(skybox, riggedModel, clothNode);
        auto pos_anim_id = rgb->animateVertexAttribute(clothMesh, "position");
        auto nrm_anim_id = rgb->animateVertexAttribute(clothMesh, "normal");
        this->scene = rgb->create(rg);
        this->bg = this->scene->drawable(bg_id);
        this->model = this->scene->drawable(model_id);
        this->cloth = this->scene->drawable(cloth_id);
        this->clothVertices = this->scene->animation(pos_anim_id);
        this->clothNormals = this->scene->animation(nrm_anim_id);
        t0 = std::chrono::high_resolution_clock::now();
        phys_t = 0;
    }

    void updateAnimation(DrawContext* dc) {
        float target_time = FloatSeconds(dc->timestamp() - t0).count();
        updateCloth(target_time, clothVertices->beginWrite(dc), clothNormals->beginWrite(dc));
    }

    void stepPhysics(Vec3f* V, Vec3f* N, Vec3i* tris) {
        const float mass_tri_to_vert = gsm * dx * dx / 8000;
        const float contact_shell = 0.01f;
        const Vec3f C0 = Vec3f(0, 0, 1.6f);
        const float R0 = 0.35f;
        for (int i = 0; i < nphys; ++ i) {
            acc[i] = Vec3f(0, 0, -9.81f);
            x0[i] = V[i];
        }
        for (int i = 0; i < ntris; ++ i) {
            auto [p, q, r] = tris[i];
            auto nvec = cross(V[q] - V[p], V[r] - V[p]);
            acc[p] += -std::abs(dot(nvec, vel[p])) * vel[p] / mass_tri_to_vert;
            acc[r] += -std::abs(dot(nvec, vel[r])) * vel[r] / mass_tri_to_vert;
        }
        if (false) {
            for (int i = 0; i < nphys; ++ i) {
                Vec3 D_circ = V[i] - C0;
                float circle_d = D_circ.norm() - R0;
                if (0.000001f < circle_d && circle_d < r_ofs) {
                    float a = (circle_d < t_ofs) ? k_cp / circle_d : k_c*(r_ofs - circle_d);
                    if (std::isnan(a))
                        continue;
                    acc[i] += D_circ.normalized() * a;
                }
            }
        }
        for (int i = 0; i < nphys; ++ i) vel[i] += acc[i] * dt_phys;
        for (int i = 0; i < nphys; ++ i) V[i] += vel[i] * dt_phys;
        if (true) {
            // calculate constraints
            constraints.clear();
            jacobians.clear();
            int k = 0;
            for (int j = 0; j <= height; ++ j) {
                for (int i = 0; i <= width; ++ i) {
                    Vec3 D_circ = V[k] - C0;
                    float circle_d = D_circ.norm();
                    if (circle_d < R0 + contact_shell) {
                        auto& C = constraints.emplace_back();
                        C.C = circle_d - R0;
                        C.alpha_tilde = alpha_rigid;
                        C.lambda = 0;
                        C.k = k;
                        C.type = ConstraintType::Ball;
                        C.jac_begin = jacobians.size();
                        auto D_N = D_circ / circle_d;
                        jacobians.emplace_back(k, D_N);
                        C.jac_end = jacobians.size();
#if false
                        float a = dot(vel[k], vel[k]);
                        if (a > 1e-6) {
                            float b = 2*dot(vel[k], C0) - 2*dot(V[k], vel[k]);
                            float c = dot(V[k], V[k]) - 2*dot(V[k], C0) + dot(C0, C0) - R0*R0;
                            float D = b*b - 4*a*c;
                            if (D > 0) {
                                float rootD = std::sqrt(D);
                                float gamma = (-b - rootD) / (2*a);
                                auto P = V[k] - gamma * vel[k];
                                auto R = (P - C0).normalized();
                                auto U = V[k] - dot(V[k] - P, R) * R;
                                auto& C_P1 = constraints.emplace_back();
                                C_P1.C = (U - P).norm();
                                if (!std::isnan(C_P1.C) && std::abs(C_P1.C) > 1e-8) {
                                    if (dot((U - P) / C_P1.C, R) < 1e-5) {
                                        C_P1.alpha_tilde = alpha_cloth / 10;
                                        C_P1.lambda = 0;
                                        C_P1.jac_begin = jacobians.size();
                                        jacobians.emplace_back(k, -(U - P) / C_P1.C);
                                        C_P1.jac_end = jacobians.size();
                                    }
                                }
                            }
                        }
#endif
                    }
                    if (V[k].z < contact_shell) {
                        auto& C = constraints.emplace_back();
                        C.C = V[k].z;
                        C.alpha_tilde = alpha_rigid;
                        C.lambda = 0;
                        C.k = k;
                        C.type = ConstraintType::Floor;
                        C.jac_begin = jacobians.size();
                        jacobians.emplace_back(k, Vec3f(0, 0, 1));
                        C.jac_end = jacobians.size();
                    }
                    if (i < width) {
                        Vec3f D = V[k + 1] - V[k];
                        float d = D.norm();
                        D /= std::max(d, 1e-5f);
                        auto& C = constraints.emplace_back();
                        C.C = d - dx;
                        C.alpha_tilde = alpha_cloth;
                        C.lambda = 0;
                        C.k = k;
                        C.type = ConstraintType::XSpring;
                        C.jac_begin = jacobians.size();
                        jacobians.emplace_back(k, -D);
                        jacobians.emplace_back(k + 1, D);
                        C.jac_end = jacobians.size();
                    }
                    if (j < height) {
                        Vec3f D = V[k + fstride] - V[k];
                        float d = D.norm();
                        D /= std::max(d, 1e-5f);
                        auto& C = constraints.emplace_back();
                        C.C = d - dx;
                        C.alpha_tilde = alpha_cloth;
                        C.lambda = 0;
                        C.k = k;
                        C.type = ConstraintType::YSpring;
                        C.jac_begin = jacobians.size();
                        jacobians.emplace_back(k, -D);
                        jacobians.emplace_back(k + fstride, D);
                        C.jac_end = jacobians.size();
                    }
                    ++k;
                }
            }
        }
        // xpbd iterations
        for (int iter = 0; iter < 20; ++iter) {
            bool converged = true;
            // solve constraints
            for (auto& C : constraints) {
                if (std::isnan(C.C)) continue;
                bool oneSided = C.type == ConstraintType::Ball || C.type == ConstraintType::Floor;
                float wj = 0;
                for (int i = C.jac_begin; i != C.jac_end; ++i) {
                    auto& grad = jacobians[i].grad;
                    int j = jacobians[i].coord_index;
                    wj += dot(grad, grad) / (mass_tri_to_vert * adj_tris[j]);
                }
                if (oneSided && C.C > 0)
                    C.lambda = 0;
                float denom = wj + C.alpha_tilde;
                if (std::abs(denom) < 1e-7) continue;
                float num = C.C + C.alpha_tilde * C.lambda;
                float dlam = -num / denom;
                float newLambda = C.lambda + dlam;
                if (oneSided && newLambda < 0) {
                    dlam = -C.lambda;
                    newLambda = 0;
                }
                C.lambda = newLambda;
                if (std::isnan(C.lambda)) continue;
                if (std::abs(dlam) > 1e-6)
                    converged = false;
                for (int i = C.jac_begin; i != C.jac_end; ++i) {
                    auto& grad = jacobians[i].grad;
                    int j = jacobians[i].coord_index;
                    V[j] += dlam * grad / (mass_tri_to_vert * adj_tris[j]);
                }
            }
            if (converged) break;
            // update constraints
            for (auto& C : constraints) {
                switch (C.type) {
                    case ConstraintType::Ball: {
                        Vec3 D_circ = V[C.k] - C0;
                        float circle_d = D_circ.norm();
                        C.C = circle_d - R0;
                        jacobians[C.jac_begin].grad = D_circ / circle_d;
                        break;
                    }
                    case ConstraintType::Floor: {
                        C.C = V[C.k].z;
                        break;
                    }
                    case ConstraintType::XSpring: {
                        Vec3f D = V[C.k + 1] - V[C.k];
                        float d = D.norm();
                        D /= std::max(d, 1e-5f);
                        C.C = d - dx;
                        jacobians[C.jac_begin].grad = -D;
                        jacobians[C.jac_begin + 1].grad = D;
                        break;
                    }
                    case ConstraintType::YSpring: {
                        Vec3f D = V[C.k + fstride] - V[C.k];
                        float d = D.norm();
                        D /= std::max(d, 1e-5f);
                        C.C = d - dx;
                        jacobians[C.jac_begin].grad = -D;
                        jacobians[C.jac_begin + 1].grad = D;
                        break;
                    }
                }
            }
        }
        // update velocities
        for (int i = 0; i < nphys; ++ i)
            vel[i] = (V[i] - x0[i]) / dt_phys;
        // dashpot damping
        if (false) {
            constexpr float kappa = 0.25f * dt_phys;
            int k = 0;
            for (int j = 0; j <= height; ++ j) {
                for (int i = 0; i <= width; ++ i) {
                    if (i < width) {
                        auto D = (V[k + 1] - V[k]).normalized();
                        auto v_rel = dot(D, vel[k + 1] - vel[k]);
                        vel[k] += kappa * v_rel * D;
                        vel[k + 1] -= kappa * v_rel * D;
                    }
                    if (j < height) {
                        auto D = (V[k + fstride] - V[k]).normalized();
                        auto v_rel = dot(D, vel[k + fstride] - vel[k]);
                        vel[k] += kappa * v_rel * D;
                        vel[k + fstride] -= kappa * v_rel * D;
                    }
                    ++k;
                }
            }
        }
        // global energy diffusion
        if (true) {
            constexpr float kappa = 0.3f;
            constexpr float gamma = 0.15f;
            float newKtot = 0;
            for (int k = 0; k < nphys; ++ k)
                K[k] = 0.5f * mass_tri_to_vert * adj_tris[k] * dot(vel[k], vel[k]);
            int k = 0;
            for (int j = 0; j <= height; ++j) {
                for (int i = 0; i <= width; ++i) {
                    int n = 0;
                    float sumK = 0;
                    if (0 < i) {
                        sumK += K[k - 1];
                        ++n;
                    }
                    if (i < width) {
                        sumK += K[k + 1];
                        ++n;
                    }
                    if (0 < j) {
                        sumK += K[k - fstride];
                        ++ n;
                    }
                    if (j < height) {
                        sumK += K[k + fstride];
                        ++ n;
                    }
                    sumK /= n;
                    K_new[k] = (1 - gamma) * (K[k] + kappa * (sumK - K[k]));
                    newKtot += K_new[k];
                    ++k;
                }
            }
            float scale = 1.0f;
            constexpr float gain_limit = 1.1f;
            if (K_total > 0 && newKtot > gain_limit * K_total && newKtot > 1e-10f)
                scale = std::sqrt(gain_limit * K_total / newKtot);
            for (k = 0; k < nphys; ++ k) {
                if (K[k] < 1e-9f || K_new[k] <= 0)
                    vel[k] = 0;
                else
                    vel[k] *= scale * std::sqrt(K_new[k] / K[k]);
                //V[k] = x0[k] + vel[k] * dt_phys;
            }
            K_total = std::min(newKtot, gain_limit * K_total);
        }
        phys_t += dt_phys;
    }

    void updateCloth(float target_t, Animation::Buffer vbuf, Animation::Buffer nbuf) {
        const int n = clothGeom->numVertices();
        const int m = clothGeom->numTriangles();

        auto V = clothGeom->positions();
        auto N = clothGeom->vertices.property<Vec3f>("normal").data();
        auto tris = clothGeom->indices();

        // Advance physics a little ahead of render time if you like
        target_t = phys_t + 10 * dt_phys;
        while (phys_t < target_t) stepPhysics(V, N, tris);  // or just stepPhysics(V, vel, acc, ...)

        // Recompute vertex normals from triangles
        for (int k = 0; k < n; ++k) N[k] = Vec3f(0);

        for (int k = 0; k < m; ++k) {
            auto [p, q, r] = tris[k];

            Vec3f e1 = V[q] - V[p];
            Vec3f e2 = V[r] - V[p];
            Vec3f Nk = normalize(cross(e1, e2));

            N[p] += Nk;
            N[q] += Nk;
            N[r] += Nk;
        }

        for (int k = 0; k < n; ++k) N[k] = normalize(N[k]);

        // Upload to GPU
        vbuf.write(V, V + n);
        nbuf.write(N, N + n);
    }
};

int main() {
    Diagnostics::enable(std::cerr);
    auto engine = physics::PhysicsEngine::create();
    auto window = Window::create(validationEnabled, "Cloth demo", 1600, 900);
    Graphics gfx(window.get());
    gfx.scene->camera(vec3(0, -5, 3), vec3(0, 0, 1), vec3(0, 0, 1));  

    Arcball arcball(gfx.scene.get(), 0, 0, 1, 1);
    OrbitControl vc(gfx.scene.get(), std::sqrt(29.0));
    mat4 modelRotation(1);
    while (!window->shouldClose()) {
        window->pollEvents();
        mat4 dragRotation(1);
        if (arcball.dragInProgress())
            dragRotation = arcball.dragMatrix<glm::mat4>();
        if (arcball.dragCompleted()) {
            modelRotation = dragRotation * modelRotation;
            dragRotation = mat4(1);
        }
        vc.update();
        DrawScope dc(window.get());
        gfx.updateAnimation(dc);
        gfx.bg->draw(dc);
        gfx.model->draw(dc, dragRotation * modelRotation);
        gfx.cloth->draw(dc);
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}