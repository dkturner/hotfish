#include <hotfish/hotfish.hpp>
#include <hotfish/scenegraph.hpp>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <iomanip>
#include <iostream>

using namespace glm;
using namespace hotfish;
using namespace hotfish::scene;

std::string str(const mat4& m) {
    std::stringstream s;
    s << std::fixed << std::setprecision(2);
    for (int i = 0; i < 4; ++ i) {
        for (int j = 0; j < 4; ++ j)
            s << std::setw(6) << m[j][i];
        if (i < 3) s << std::endl;
    }
    return s.str();
}

template<typename ...Args>
std::string cols(int w, Args ...args) {
    std::stringstream s;
    std::string strs[] = { args... };
    std::array<int, sizeof...(args)> i {};
    while (true) {
        bool any = false;
        for (int j = 0; j < i.size(); ++ j) {
            int x = 0;
            while(i[j] < strs[j].length()) {
                any = true;
                if (strs[j][i[j]] == '\n') {
                    ++i[j];
                    break;
                } else {
                    s << strs[j][i[j]++];
                    ++x;
                }
            }
            s << std::setw(w - x) << ' ';
        }
        if (!any)
            break;
        s << std::endl;
    }
    return s.str();
}

struct LocalSpace {
    joint_id joint;
    std::string name;
    LocalSpace* parent;
    mat4 M, L, C, Cinv;
    float pitch, yaw, roll;
    float stretch;
};

class Graphics {
   public:
    std::unique_ptr<RenderGraph> scene;
    Drawable* riggedFigure;
    Drawable* axes;
    std::list<LocalSpace> joints;

    Graphics(ResourceGroup* rg) {
        auto scene = std::make_unique<Scene>();
        //scene->add<Horizon>()->floorPattern = FloorPattern::checkerboard;
        auto riggedModel = scene->loadglTF("low_poly_rigged_human.glb");
        auto axesModel = scene->loadglTF("/home/david/axes.glb");
        axesModel = scene->add<Apply>()->set(scene->add<Transform>()->scale(0.5))->then(axesModel);
        auto rgb = scene->addRenderer();
        auto riggedFigurelId = rgb->addDrawable(riggedModel);
        walkJoints(rgb.get(), nullptr, rgb->rootJoints(riggedFigurelId));
        auto axesId = rgb->addDrawable(axesModel);
        this->scene = rgb->create(rg);
        this->riggedFigure = this->scene->drawable(riggedFigurelId);
        this->axes = this->scene->drawable(axesId);
    }

    void walkJoints(RenderGraphBuilder* rgb, LocalSpace* parent, std::vector<joint_id> jl) {
        for (auto jid : jl) {
            LocalSpace* child = &joints.emplace_back(LocalSpace {
                .joint = jid,
                .name = rgb->jointName(jid),
                .parent = parent,
                .M = rgb->jointTransform<mat4>(jid)
            });
            std::cout << child->name << std::endl;
            makeCanonical(child);
            // std::cout << cols(30, str(parentXf), str(childXf), str(local), str(canon)) << std::endl;
            walkJoints(rgb, child, rgb->childJoints(jid));
        }
    }

    void makeCanonical(LocalSpace* ls) {
        // Create a canonical local coordinate space for the joint. The z-axis points
        // away from the parent joint (i.e. along the bone axis), the x-axis is then
        // k_j x k_p, or i_p if the bones are parallel, and the y-axis is picked to
        // create a right-handed coordinate system.
        const mat4 eye(1);
        const mat4& Mp = ls->parent == nullptr ? eye : ls->parent->M;
        const mat4& Mj = ls->M;
        vec3 kp = ls->parent == nullptr ? vec3( 0, 0, 1) : vec3(ls->parent->L[2]);
        vec3 ip = ls->parent == nullptr ? vec3(-1, 0, 0) : vec3(ls->parent->L[0]);
        auto xp = vec3(Mp[3][0], Mp[3][1], Mp[3][2]); // project (0, 0, 0, 1) to world-space
        auto xj = vec3(Mj[3][0], Mj[3][1], Mj[3][2]);
        auto lambda = length(xj - xp);
        if (abs(lambda) < 1e-5) {
            if (ls->parent == nullptr) {
                ls->L = ls->C = ls->Cinv = eye;
            } else {
                ls->L = ls->parent->L;
                ls->C = ls->parent->C;
                ls->Cinv = ls->parent->Cinv;
            }
            return;
        }
        auto kj = (xj - xp) / lambda;
        auto ij = cross(kj, kp);
        auto s = length(ij);
        if (abs(s) < 1e-5)
            ij = ip;
        else
            ij /= s;
        auto jj = cross(kj, ij);
        ls->L = mat4(vec4(ij, 0), vec4(jj, 0), vec4(kj, 0), vec4(xp, 1));
        ls->C = inverse(ls->M) * ls->L;
        ls->Cinv = inverse(ls->C);
    }

    void pitch(LocalSpace* ls, float angle) {
        ls->pitch = angle;
        mat4 A = rotate(rotate(rotate(mat4(1), ls->pitch, vec3(1, 0, 0)), ls->yaw, vec3(0, 1, 0)), ls->roll, vec3(0, 0, 1));
        A = ls->C * A * ls->Cinv;
        riggedFigure->joint(ls->joint)->setRotation(A);
    }
};

int main() {
    auto window = Window::create(validationEnabled, "Marionette demo", 800, 600);
    Graphics gfx(window.get());
    vec3 cameraOriginalPos = vec3(0, -5, 2);
    float cameraRotate = 0, cameraPitch = 0, cameraZoom = 1;
    std::array names = { "UpperArm_R", "LowerArm_R", "UpperArm_L", "LowerArm_L", "UpperLeg_L", "UpperLeg_R" };
    int idx = 0;
    bool mouseDown = false;
    bool dragging;
    WindowCoordinate dragStart;
    while (!window->shouldClose()) {
        window->pollEvents();
        float dcR = 0, dcP = 0, dcZ = 0;
        if (window->mouseButtons().leftPressed()) {
            if (!dragging) {
                dragStart = window->mousePosition();
                dragging = true;
                window->cursorMode(lockedCursor);
            }
        }
        if (dragging) {
            auto pos = window->mousePosition();
            dcR = (dragStart.x - pos.x) * M_PI / 300;
            dcP = (dragStart.y - pos.y) * M_PI / 300;
        }
        if (!window->mouseButtons().leftPressed()) {
            if (dragging) {
                cameraRotate += dcR;
                cameraPitch += dcP;
                dcR = dcP = dcZ = 0;
                dragging = false;
                window->cursorMode(normalCursor);
            }
        }
        vec3 cameraPos = vec3(
            scale(
                rotate(
                    rotate(mat4(1), cameraRotate + dcR, vec3(0, 0, 1)),
                    cameraPitch + dcP, vec3(1, 0, 0)),
                vec3(cameraZoom + dcZ)) * vec4(cameraOriginalPos, 1)
        );
        gfx.scene->camera(cameraPos, vec3(0, 0, 1), vec3(0, 0, 1));
        DrawScope dc(window.get());
        // TODO
        // gfx.scene->drawBackground(dc);
        gfx.riggedFigure->draw(dc);
        gfx.axes->draw(dc);
        for (auto& j : gfx.joints) {
            if (j.name == names[idx]) {
                gfx.pitch(&j, 0.5 * sin(gfx.scene->elapsedSeconds(dc) * 2.0f));
                gfx.axes->draw(dc, j.L);
            }
        }
        if (window->mouseButtons().rightPressed()) {
            mouseDown = true;
        } else if (mouseDown) {
            mouseDown = false;
            idx += 1;
            if (idx == names.size())
                idx = 0;
        }
    }
    window->waitIdle();
    return EXIT_SUCCESS;
}