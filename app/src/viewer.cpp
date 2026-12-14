// froxel_viewer: shows the rendered smoke of the integrated pipeline in a window.
//
// Same pipeline as froxel_app, for one camera: world step, froxel sampling, turbulence synthesis,
// detail transport, compose, ray march. The image is read back from the GPU every frame and shown
// with raylib. The start screen has input fields for the settings; Start builds the pipeline with them.
// The window closes only with its close button.
//
// Controls: drag with the left mouse button to orbit, mouse wheel to zoom,
//           H toggles hybrid / world only, Space pauses, Escape returns to the settings.
#include "compose.hpp"
#include "scene.hpp"

#include "camera/history.hpp"
#include "detail/gpu_turbulence.hpp"
#include "gpu/buffer.hpp"
#include "gpu/compute.hpp"
#include "gpu/context.hpp"
#include "gpu/float_volume.hpp"
#include "gpu/solids.hpp"
#include "render/froxel_renderer.hpp"
#include "transport/transport_gpu.hpp"
#include "world/froxel_world.hpp"
#include "world/world_solver.hpp"

#include <raylib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ff;

struct Settings {
    uint32_t imageWidth = 960, imageHeight = 540;  // render resolution
    camera::FroxelGrid froxels;                    // 160 x 90 x 64
    uint32_t worldN = 64;                          // world cells per axis
    double strength = 1.0;                         // turbulence synthesis
    int maxLayers = 6;
    uint32_t seed = 816519392;                     // fixed random default
    float decay = 0.97f;                           // detail transport, per frame
    int scene = 0;                                 // kScenes
    int lighting = 0;                              // kLightings
};

// Camera on a sphere around the plume, looking at its center.
struct Orbit {
    float angle = 0.0f;      // around +Y, radians
    float elevation = 0.1f;  // radians
    float distance = 7.0f;   // m
    glm::vec3 target{0.0f, 3.0f, 0.0f};

    camera::Camera get(float aspect) const {
        camera::Camera cam;
        const glm::vec3 dir{std::sin(angle) * std::cos(elevation), std::sin(elevation),
                            std::cos(angle) * std::cos(elevation)};
        cam.position = target + distance * dir;
        cam.yaw = -angle;  // yaw 0 looks along -Z
        cam.pitch = -elevation;
        cam.aspect = aspect;
        cam.zNear = 0.2f;
        cam.zFar = 30.0f;
        return cam;
    }
};

// Converts the renderer's linear radiance (one f32 per pixel) to 8-bit gray with gamma 2.2, four pixels
// packed into one u32, so the CPU reads back a quarter of the data and does no per-pixel work.
constexpr std::string_view kToGrayWgsl = R"WGSL(
@group(0) @binding(0) var<storage, read> radiance: array<f32>;
@group(0) @binding(1) var<storage, read_write> gray: array<u32>;

fn to_byte(x: f32) -> u32 {
    return u32(round(255.0 * pow(clamp(x, 0.0, 1.0), 1.0 / 2.2)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&gray)) {
        return;
    }
    var word = 0u;
    for (var k = 0u; k < 4u; k++) {
        let p = 4u * i + k;
        if (p < arrayLength(&radiance)) {
            word |= to_byte(radiance[p]) << (8u * k);
        }
    }
    gray[i] = word;
}
)WGSL";

enum Scene { Open, Box, Sphere, Obstacle };
constexpr const char* kLightings[] = {"Flat", "Sun", "Studio"};

// Render settings of a lighting option. Flat: brightness from height only. Sun: directional light through
// the smoke with self-shadowing and shaded density gradients over a tiled floor. Studio: the same light
// on a dark backdrop with a matte floor that has an opening at the smoke source.
render::RenderSettings lightingSettings(int lighting) {
    render::RenderSettings r;
    if (lighting >= 1) {
        r.singleScattering = true;
        r.densityRelief = true;
        r.showFloor = true;
    }
    if (lighting == 2) {
        r.studioBackdrop = true;
        r.extinction = 1.15f;
        r.outletCenter = {0.0f, 0.0f};
        r.outletRadius = 0.9f;
    }
    return r;
}
constexpr const char* kScenes[] = {"Open", "Box", "Sphere", "Obstacle"};

// Closed box around the plume: four side walls and a lid; the floor of the world box closes it below.
// Walls are two world cells thick, so every wall covers whole cells. Inside: x, z in [-2.5, 2.5] m,
// y in [0, 6] m.
std::vector<gpu::Solid> boxWalls(const world::SolverSettings& ws) {
    const float a = 2.5f, height = 6.0f, t = ws.cellSize;  // inner half width, inner height, half thickness
    const float outer = a + 2 * t, wallHalfHeight = (height + 2 * t) / 2;
    return {
        gpu::Solid::box({a + t, wallHalfHeight, 0}, {t, wallHalfHeight, outer}, 0),
        gpu::Solid::box({-a - t, wallHalfHeight, 0}, {t, wallHalfHeight, outer}, 0),
        gpu::Solid::box({0, wallHalfHeight, a + t}, {outer, wallHalfHeight, t}, 0),
        gpu::Solid::box({0, wallHalfHeight, -a - t}, {outer, wallHalfHeight, t}, 0),
        gpu::Solid::box({0, height + t, 0}, {outer, t, outer}, 0),
    };
}

// Solid shapes of a scene for the world solver.
std::vector<gpu::Solid> sceneSolids(int scene, const world::SolverSettings& ws) {
    switch (scene) {
    case Box: return boxWalls(ws);
    case Sphere: return {gpu::Solid::inverseSphere({0.0f, 3.5f, 0.0f}, 3.5f)};  // closed ball, radius 3.5 m
    case Obstacle: return {gpu::Solid::box({0.0f, 4.0f, 0.0f}, {1.5f, 0.4f, 1.5f}, 0.1f, {}, 0.6f)};  // slab above the source
    default: return {};
    }
}

detail::DetailSettings turbulenceSettings(const Settings& s) {
    detail::DetailSettings d;
    d.rule = detail::LayerRule::OnScreen;
    d.strength = s.strength;
    d.maxLayers = s.maxLayers;
    d.seed = s.seed;
    return d;
}

// The whole pipeline for one camera.
struct Simulation {
    const gpu::GpuContext& ctx;
    world::WorldSolver solver;
    world::SmokeSource source = app::plumeSource();
    detail::WorldField worldGeometry;
    detail::GpuTurbulence turbulence;

    camera::FroxelGrid grid;
    gpu::Extent3D size;
    camera::CameraHistory history;
    world::FroxelWorldFields fields;
    detail::FroxelDetail detailVelocity;
    gpu::FloatVolume detailPrevious, detailCurrent;
    gpu::FloatVolume fine;
    render::RenderTarget image;
    render::RenderSettings renderSettings;
    bool worldLight;  // the renderer reads the world density (directional light, floor)

    world::FroxelWorldSampler sampler;
    render::WorldLightCache lightCache;
    transport::GpuTransport detailTransport;
    render::FroxelRenderer renderer;
    gpu::ComputeProgram compose;
    gpu::ComputeProgram toGray;
    gpu::GpuBuffer gray;  // 8-bit image, 4 pixels per u32
    uint32_t pixels;
    transport::Settings transportSettings;

    Simulation(const gpu::GpuContext& context, const Settings& s)
        : ctx(context),
          solver(ctx, app::worldSettings(s.worldN)),
          worldGeometry(solver.settings().n, double(solver.settings().cellSize), glm::dvec3(solver.settings().origin)),
          turbulence(ctx, worldGeometry, turbulenceSettings(s)),
          grid(s.froxels),
          size{grid.nx, grid.ny, grid.nz},
          fields(ctx, grid),
          detailVelocity(ctx, grid),
          detailPrevious(ctx, size, "detail previous"),
          detailCurrent(ctx, size, "detail current"),
          fine(ctx, size, "fine density"),
          image(ctx, s.imageWidth, s.imageHeight),
          renderSettings(lightingSettings(s.lighting)),
          worldLight(s.lighting >= 1),
          sampler(ctx),
          lightCache(ctx),
          detailTransport(ctx),
          renderer(ctx),
          compose(ctx, "compose", app::composeWgsl,
                  {gpu::BindingKind::Texture3D, gpu::BindingKind::Texture3D, gpu::BindingKind::StorageTexture3D}),
          toGray(ctx, "to_gray", kToGrayWgsl, {gpu::BindingKind::ReadOnlyStorage, gpu::BindingKind::Storage}),
          gray(ctx, (uint64_t(s.imageWidth) * s.imageHeight + 3) / 4 * 4, WGPUBufferUsage_Storage, "gray image"),
          pixels(s.imageWidth * s.imageHeight),
          transportSettings{solver.settings().dt, s.decay, 1.0f} {
        solver.setSources({&source, 1});
        const std::vector<gpu::Solid> solids = sceneSolids(s.scene, solver.settings());
        solver.setSolids(solids);
        if (s.scene == Obstacle) renderSettings.solids = solids;  // container walls stay invisible
        turbulence.useVorticity(solver.volumes().vorticity);
    }

    // One frame; returns the image as 8-bit gray, top row first.
    std::vector<uint8_t> frame(const camera::Camera& cam, bool hybrid, bool paused) {
        if (!paused) solver.step();
        history.advance(cam, grid);
        sampler.dispatch(ctx, solver.volumes(), cam, fields);
        detailVelocity.synthesize(turbulence, cam);
        gpu::submit(ctx, "frame", [&](WGPUCommandEncoder enc) {
            transport::GpuFroxelFields in;
            for (int a = 0; a < 3; ++a) in.velocity[a] = &fields.velocity[a];
            in.worldDensity = &fields.density;
            in.detailVelocity = &detailVelocity.buffer();
            detailTransport.encode(ctx, enc, history, transportSettings, in, detailPrevious, detailCurrent);

            const gpu::Binding bindings[] = {gpu::Binding::of(fields.density.view()),
                                             gpu::Binding::of(detailCurrent.view()), gpu::Binding::of(fine.view())};
            compose.encode(ctx, enc, bindings, gpu::workgroups(size));

            const render::WorldDensity world{solver.volumes().density, solver.volumes().cells};
            const render::WorldDensity lit = worldLight ? lightCache.encode(ctx, enc, world) : world;
            renderer.encode(ctx, enc, cam, grid, hybrid ? fine : fields.density, image, renderSettings, nullptr,
                            worldLight ? &lit : nullptr);

            const gpu::Binding grayBindings[] = {gpu::Binding::of(image.buffer()), gpu::Binding::of(gray)};
            toGray.encode(ctx, enc, grayBindings, {uint32_t((gray.size() / 4 + 63) / 64), 1, 1});
        });
        std::swap(detailPrevious, detailCurrent);
        return gray.read(ctx, pixels);
    }
};

// ---------------------------------------------------------------------------------------- user interface

// A normal system font if one is found, otherwise raylib's built-in font.
Font loadFont() {
    for (const char* path : {"C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"})
        if (FileExists(path)) return LoadFontEx(path, 40, nullptr, 0);
    return GetFontDefault();
}

void text(const Font& font, const std::string& s, float x, float y, float size, Color color) {
    DrawTextEx(font, s.c_str(), {x, y}, size, 0.0f, color);
}

// Draws a button and returns true when it was clicked.
bool button(const Font& font, const char* label, Rectangle r, bool enabled) {
    const bool hover = enabled && CheckCollisionPointRec(GetMousePosition(), r);
    const Color color = !enabled ? Color{80, 80, 80, 255} : hover ? Color{70, 130, 200, 255} : Color{50, 100, 170, 255};
    DrawRectangleRounded(r, 0.2f, 8, color);
    const Vector2 extent = MeasureTextEx(font, label, 28.0f, 0.0f);
    text(font, label, r.x + (r.width - extent.x) / 2, r.y + (r.height - extent.y) / 2, 28.0f, WHITE);
    return hover && IsMouseButtonReleased(MOUSE_BUTTON_LEFT);
}

// v with at most `decimals` decimal places, without trailing zeros.
std::string format(double v, int decimals) {
    char s[32];
    std::snprintf(s, sizeof(s), "%.*f", decimals, v);
    std::string t = s;
    if (t.find('.') != std::string::npos) {
        while (t.back() == '0') t.pop_back();
        if (t.back() == '.') t.pop_back();
    }
    return t;
}

// A labeled input field for one number in [min, max], optionally with a slider next to it.
struct NumberField {
    const char* label;
    std::string text;
    double min, max;
    int decimals;  // 0: integer
    bool slider;

    bool valid() const {
        if (text.empty()) return false;
        char* end = nullptr;
        const double v = std::strtod(text.c_str(), &end);
        if (*end != '\0' || v < min || v > max) return false;
        return decimals > 0 || v == std::floor(v);
    }
    double value() const { return std::strtod(text.c_str(), nullptr); }
    void set(double v) { text = format(std::clamp(v, min, max), decimals); }
};

struct Resolution {
    const char* name;
    uint32_t width, height;
};

constexpr Resolution kResolutions[] = {
    {"480 x 270", 480, 270},          {"640 x 360", 640, 360},          {"960 x 540", 960, 540},
    {"HD  1280 x 720", 1280, 720},    {"Full HD  1920 x 1080", 1920, 1080},
    {"2K  2560 x 1440", 2560, 1440},  {"4K  3840 x 2160", 3840, 2160},
};

// A dropdown: a box showing the selected option; a click opens a list below it.
struct Dropdown {
    const char* label;
    std::vector<std::string> options;
    int selected = 0;
    bool open = false;
    Rectangle box{};

    Rectangle item(int i) const { return {box.x, box.y + box.height * float(i + 1), box.width, box.height}; }

    // Returns true if the click belonged to this dropdown.
    bool click(Vector2 mouse) {
        if (open) {
            for (int i = 0; i < int(options.size()); ++i)
                if (CheckCollisionPointRec(mouse, item(i))) selected = i;
            open = false;
            return true;
        }
        open = CheckCollisionPointRec(mouse, box);
        return open;
    }

    void drawBox(const Font& font, float labelX) const {
        text(font, label, labelX, box.y + 6, 20, RAYWHITE);
        DrawRectangleRec(box, Color{45, 45, 45, 255});
        DrawRectangleLinesEx(box, 2, open ? Color{90, 150, 220, 255} : Color{110, 110, 110, 255});
        text(font, options[size_t(selected)], box.x + 8, box.y + 6, 20, WHITE);
        const float ax = box.x + box.width - 22, ay = box.y + 14;
        DrawTriangle({ax, ay}, {ax + 6, ay + 7}, {ax + 12, ay}, RAYWHITE);
    }

    void drawList(const Font& font, Vector2 mouse) const {
        if (!open) return;
        for (int i = 0; i < int(options.size()); ++i) {
            const Rectangle r = item(i);
            const bool hover = CheckCollisionPointRec(mouse, r);
            DrawRectangleRec(r, hover ? Color{70, 130, 200, 255} : i == selected ? Color{60, 60, 60, 255} : Color{45, 45, 45, 255});
            text(font, options[size_t(i)], r.x + 8, r.y + 6, 20, WHITE);
        }
        DrawRectangleLinesEx({box.x, box.y + box.height, box.width, box.height * float(options.size())}, 1,
                             Color{110, 110, 110, 255});
    }
};

// The settings form: two dropdowns and number fields in two columns, one of them focused for typing.
struct SettingsForm {
    Dropdown resolution{"Resolution", {}, 2};
    Dropdown scene{"Scene", {kScenes, kScenes + std::size(kScenes)}, 0};
    Dropdown lighting{"Lighting", {kLightings, kLightings + std::size(kLightings)}, 0};
    std::vector<NumberField> fields;
    int focus = -1;
    bool fresh = false;  // the focused field was just selected: typing replaces its text
    int dragging = -1;   // field whose slider is being dragged

    void select(int i) {
        focus = i;
        fresh = true;
    }

    explicit SettingsForm(const Settings& s) {
        for (int i = 0; i < int(std::size(kResolutions)); ++i) {
            resolution.options.push_back(kResolutions[i].name);
            if (kResolutions[i].width == s.imageWidth && kResolutions[i].height == s.imageHeight) resolution.selected = i;
        }
        scene.selected = s.scene;
        lighting.selected = s.lighting;
        fields = {
            {"Froxels x", format(s.froxels.nx, 0), 8, 256, 0, true},
            {"Froxels y", format(s.froxels.ny, 0), 8, 256, 0, true},
            {"Froxels z", format(s.froxels.nz, 0), 8, 256, 0, true},
            {"World cells per axis", format(s.worldN, 0), 16, 255, 0, true},
            {"Turbulence strength", format(s.strength, 2), 0, 10, 2, true},
            {"Turbulence layers", format(s.maxLayers, 0), 1, 8, 0, true},
            {"Noise seed", format(s.seed, 0), 0, 4294967295.0, 0, false},
            {"Detail decay per frame", format(s.decay, 3), 0, 1, 3, true},
        };
    }

    bool valid() const {
        return std::all_of(fields.begin(), fields.end(), [](const NumberField& f) { return f.valid(); });
    }

    Settings settings() const {
        auto v = [&](int i) { return fields[size_t(i)].value(); };
        Settings s;
        s.imageWidth = kResolutions[resolution.selected].width;
        s.imageHeight = kResolutions[resolution.selected].height;
        s.scene = scene.selected;
        s.lighting = lighting.selected;
        s.froxels = {uint32_t(v(0)), uint32_t(v(1)), uint32_t(v(2))};
        s.worldN = uint32_t(v(3));
        s.strength = v(4);
        s.maxLayers = int(v(5));
        s.seed = uint32_t(v(6));
        s.decay = float(v(7));
        return s;
    }

    // Handles typing into the focused field. Keys come from raylib's queues, so fast typing is not lost.
    void input() {
        for (int c = GetCharPressed(); c > 0; c = GetCharPressed()) {
            if (focus < 0 || !((c >= '0' && c <= '9') || c == '.')) continue;
            std::string& t = fields[size_t(focus)].text;
            if (fresh) t.clear();
            fresh = false;
            if (t.size() < 12) t += char(c);
        }
        for (int k = GetKeyPressed(); k > 0; k = GetKeyPressed()) {
            if (focus < 0) continue;
            if (k == KEY_BACKSPACE) {
                std::string& t = fields[size_t(focus)].text;
                if (fresh) t.clear();
                else if (!t.empty()) t.pop_back();
                fresh = false;
            } else if (k == KEY_TAB) {
                select((focus + 1) % int(fields.size()));
            } else if (k == KEY_ENTER || k == KEY_ESCAPE) {
                focus = -1;
            }
        }
        if (focus >= 0 && IsKeyPressedRepeat(KEY_BACKSPACE) && !fields[size_t(focus)].text.empty())
            fields[size_t(focus)].text.pop_back();
    }

    // Draws the form with its top left corner at (x, y). Left column: resolution, then the grid fields;
    // right column: scene, then the turbulence and transport fields.
    void draw(const Font& font, float x, float y) {
        const float rowHeight = 46, columnWidth = 440, labelWidth = 200, boxWidth = 110, sliderWidth = 100;
        const Vector2 mouse = GetMousePosition();
        bool click = IsMouseButtonPressed(MOUSE_BUTTON_LEFT);

        resolution.box = {x + labelWidth, y, 200, 34};
        scene.box = {x + columnWidth + labelWidth, y, 200, 34};
        lighting.box = {x + columnWidth + labelWidth, y + 5 * rowHeight, 200, 34};  // right column, below the fields
        Dropdown* dropdowns[] = {&resolution, &scene, &lighting};
        if (click) {
            // an open list takes the click; otherwise a dropdown box may open
            Dropdown* open = nullptr;
            for (Dropdown* d : dropdowns)
                if (d->open) open = d;
            if (open) {
                open->click(mouse);
                click = false;
            } else {
                for (Dropdown* d : dropdowns)
                    if (d->click(mouse)) click = false;
            }
            focus = -1;
        }
        resolution.drawBox(font, x);
        scene.drawBox(font, x + columnWidth);
        lighting.drawBox(font, x + columnWidth);

        for (size_t i = 0; i < fields.size(); ++i) {
            const NumberField& f = fields[i];
            const bool left = i < 4;
            const float fx = x + (left ? 0.0f : columnWidth), fy = y + float(left ? i + 1 : i - 3) * rowHeight;
            const Rectangle box{fx + labelWidth, fy, boxWidth, 34};
            const Rectangle track{box.x + boxWidth + 16, fy + 15, sliderWidth, 4};
            const Rectangle sliderArea{track.x - 8, fy, track.width + 16, 34};
            if (click && CheckCollisionPointRec(mouse, box)) select(int(i));
            if (click && f.slider && CheckCollisionPointRec(mouse, sliderArea)) dragging = int(i);
            if (dragging == int(i)) {
                if (IsMouseButtonDown(MOUSE_BUTTON_LEFT))
                    fields[i].set(f.min + std::clamp((mouse.x - track.x) / track.width, 0.0f, 1.0f) * (f.max - f.min));
                else
                    dragging = -1;
            }

            text(font, f.label, fx, fy + 6, 20, RAYWHITE);
            DrawRectangleRec(box, Color{45, 45, 45, 255});
            const Color border = !f.valid() ? Color{230, 90, 90, 255}
                                 : focus == int(i) ? Color{90, 150, 220, 255}
                                                   : Color{110, 110, 110, 255};
            DrawRectangleLinesEx(box, 2, border);
            const bool caret = focus == int(i) && int(GetTime() * 2) % 2 == 0;
            text(font, f.text + (caret ? "|" : ""), box.x + 8, box.y + 6, 20, WHITE);
            if (f.slider) {
                const double v = f.valid() ? f.value() : f.min;
                const float t = float((v - f.min) / (f.max - f.min));
                DrawRectangleRec(track, Color{90, 90, 90, 255});
                DrawRectangleRec({track.x, track.y, t * track.width, track.height}, Color{90, 150, 220, 255});
                DrawCircleV({track.x + t * track.width, track.y + 2}, dragging == int(i) ? 9.0f : 8.0f, RAYWHITE);
            }
        }

        // open lists last, on top of the fields
        resolution.drawList(font, mouse);
        scene.drawList(font, mouse);
        lighting.drawList(font, mouse);
    }
};

}  // namespace

int main() {
    // The WebGPU device must exist before raylib creates its OpenGL window: creating it afterwards
    // disturbs raylib's OpenGL context and crashes in the driver on the next frame.
    std::unique_ptr<gpu::GpuContext> ctx;
    std::string error;
    try {
        ctx = std::make_unique<gpu::GpuContext>(gpu::GpuContext::create());
    } catch (const std::exception& e) {
        error = std::string("no GPU: ") + e.what();
    }

    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(960, 540, "Froxel Fluids");
    SetExitKey(KEY_NULL);  // Escape does not close the window
    SetTargetFPS(60);
    const Font font = loadFont();
    SetTextureFilter(font.texture, TEXTURE_FILTER_BILINEAR);

    SettingsForm form{Settings{}};
    Settings settings;
    std::unique_ptr<Simulation> sim;
    Texture2D texture{};
    Orbit orbit;
    bool hybrid = true, paused = false;

    while (!WindowShouldClose()) {
        const float w = float(GetScreenWidth()), h = float(GetScreenHeight());
        const float aspect = float(settings.imageWidth) / float(settings.imageHeight);
        bool start = false;

        if (sim) {
            if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
                const Vector2 d = GetMouseDelta();
                orbit.angle -= 0.01f * d.x;
                orbit.elevation = std::clamp(orbit.elevation + 0.01f * d.y, -0.2f, 1.2f);
            }
            orbit.distance = std::clamp(orbit.distance - 0.5f * GetMouseWheelMove(), 2.0f, 15.0f);
            if (IsKeyPressed(KEY_H)) hybrid = !hybrid;
            if (IsKeyPressed(KEY_SPACE)) paused = !paused;
            try {
                const std::vector<uint8_t> pixels = sim->frame(orbit.get(aspect), hybrid, paused);
                UpdateTexture(texture, pixels.data());
            } catch (const std::exception& e) {
                error = e.what();
                sim.reset();
            }
            if (IsKeyPressed(KEY_ESCAPE)) sim.reset();  // back to the settings
        } else {
            form.input();
        }

        BeginDrawing();
        ClearBackground(Color{30, 30, 30, 255});
        if (sim) {
            // image scaled to the window, aspect ratio kept
            const float scale = std::min(w / float(texture.width), h / float(texture.height));
            const float dw = float(texture.width) * scale, dh = float(texture.height) * scale;
            DrawTexturePro(texture, {0, 0, float(texture.width), float(texture.height)},
                           {(w - dw) / 2, (h - dh) / 2, dw, dh}, {0, 0}, 0.0f, WHITE);
            char status[64];
            std::snprintf(status, sizeof(status), "%s%s   %d fps", hybrid ? "Hybrid" : "World only",
                          paused ? " (paused)" : "", GetFPS());
            text(font, status, 12, 10, 20, RAYWHITE);
        } else {
            const float x = w / 2 - 437, y = h / 2 - 210;  // form is 874 px wide
            text(font, "Froxel Fluids", x, y, 40, RAYWHITE);
            form.draw(font, x, y + 70);
            start = button(font, "Start", {w / 2 - 90, y + 360, 180, 50}, ctx && form.valid());
            if (!error.empty()) text(font, "Error: " + error, 20, h - 40, 20, Color{255, 120, 120, 255});
        }
        EndDrawing();

        // Build the pipeline after the frame that shows the click, so the window stays responsive.
        if (start) {
            try {
                settings = form.settings();
                sim = std::make_unique<Simulation>(*ctx, settings);
                if (texture.id) UnloadTexture(texture);
                Image blank = GenImageColor(int(settings.imageWidth), int(settings.imageHeight), BLACK);
                ImageFormat(&blank, PIXELFORMAT_UNCOMPRESSED_GRAYSCALE);
                texture = LoadTextureFromImage(blank);
                UnloadImage(blank);
                SetTextureFilter(texture, TEXTURE_FILTER_BILINEAR);
                orbit = Orbit{};
                hybrid = true;
                paused = false;
                error.clear();
            } catch (const std::exception& e) {
                sim.reset();
                error = e.what();
            }
        }
    }

    sim.reset();
    if (texture.id) UnloadTexture(texture);
    if (font.texture.id != GetFontDefault().texture.id) UnloadFont(font);
    CloseWindow();
    return 0;
}
