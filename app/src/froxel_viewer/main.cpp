#include "display.hpp"
#include "simulation.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using ff::viewer::Display;
using ff::viewer::Mode;
using ff::viewer::Simulation;
using ff::render::ViewMode;

struct Options {
    uint32_t frames = 0, image = 640;
    float quality = 1.6f;
    bool smokeTest = false, presentation = false, help = false, obstacles = true;
};

uint32_t parseCount(std::string_view text, uint32_t min, uint32_t max, const char* error) {
    uint32_t n;
    const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (err != std::errc{} || end != text.data() + text.size() || n < min || n > max)
        throw std::invalid_argument(error);
    return n;
}

Options options(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--no-obstacles") opts.obstacles = false;
        else if (arg == "--smoke-test") opts.smokeTest = true;
        else if (arg == "--presentation") opts.presentation = true;
        else if (arg == "--help" || arg == "-h") opts.help = true;
        else if (arg == "--frames" && i + 1 < argc)
            opts.frames = parseCount(argv[++i], 1, UINT32_MAX, "--frames expects a positive integer");
        else if (arg == "--image" && i + 1 < argc)
            opts.image = parseCount(argv[++i], 64, 4096, "--image expects an integer from 64 to 4096");
        else if (arg == "--quality" && i + 1 < argc) {
            const std::string value = argv[++i];
            size_t used = 0;
            try { opts.quality = std::stof(value, &used); } catch (const std::exception&) { used = 0; }
            if (!used || used != value.size() || !(opts.quality >= 0.25f && opts.quality <= 3.0f))
                throw std::invalid_argument("--quality expects a number from 0.25 to 3");
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + std::string(arg));
        }
    }
    if (opts.smokeTest && opts.frames)
        throw std::invalid_argument("Use either --frames N or --smoke-test");
    if (opts.smokeTest) opts.frames = 12;
    return opts;
}

struct GlfwSession {
    GlfwSession() {
        glfwSetErrorCallback([](int id, const char* error) { std::fprintf(stderr, "GLFW %d: %s\n", id, error); });
#if defined(FF_POOL_X11)
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
#endif
        if (!glfwInit()) throw std::runtime_error("GLFW could not initialize the desktop display");
    }
    ~GlfwSession() { glfwTerminate(); }
};

struct Controls {
    Mode mode = Mode::HB;
    ff::render::RenderSettings settings = ff::viewer::presentationSettings();
    bool running = true;
    bool step = false;
    bool presenting = false;
    bool imageDirty = true;
};

ImFont* loadUIFont(float pixels, bool heading) {
    namespace fs = std::filesystem;
    fs::path path;
#if defined(_WIN32)
    if (const char* windows = std::getenv("WINDIR"))
        path = fs::path(windows) / "Fonts" / (heading ? "seguisb.ttf" : "segoeui.ttf");
#elif defined(__APPLE__)
    path = fs::path("/System/Library/Fonts/Supplemental") / (heading ? "Arial Bold.ttf" : "Arial.ttf");
#else
    path = fs::path("/usr/share/fonts/truetype/dejavu") / (heading ? "DejaVuSans-Bold.ttf" : "DejaVuSans.ttf");
#endif
    std::error_code ec;
    auto* atlas = ImGui::GetIO().Fonts;
    if (fs::is_regular_file(path, ec)) {
        if (auto* font = atlas->AddFontFromFileTTF(path.string().c_str(), pixels)) return font;
    }
    ImFontConfig cfg;
    cfg.SizePixels = pixels;
    return atlas->AddFontDefault(&cfg);
}

ImFont* styleViewer(GLFWwindow* window) {
    float scaleX;
    int windowWidth, pixelWidth;
    glfwGetWindowContentScale(window, &scaleX, nullptr);
    glfwGetWindowSize(window, &windowWidth, nullptr);
    glfwGetFramebufferSize(window, &pixelWidth, nullptr);
    const float density = std::max(1.0f, float(pixelWidth) / float(std::max(1, windowWidth)));
    const float uiScale = std::clamp(scaleX / density, 1.0f, 2.0f);
    ImGui::GetIO().FontGlobalScale = 1.0f / density;
    ImGui::GetIO().FontDefault = loadUIFont(17.0f * uiScale * density, false);
    auto* heading = loadUIFont(25.0f * uiScale * density, true);
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {14, 10};
    style.FramePadding = {9, 4};
    style.ItemSpacing = {10, 6};
    style.FrameRounding = 4;
    style.GrabRounding = 3;
    style.Colors[ImGuiCol_WindowBg] = {0.057f, 0.067f, 0.078f, 1.0f};
    style.Colors[ImGuiCol_FrameBg] = {0.15f, 0.18f, 0.21f, 1.0f};
    style.Colors[ImGuiCol_Button] = {0.16f, 0.28f, 0.31f, 1.0f};
    style.Colors[ImGuiCol_ButtonHovered] = {0.19f, 0.38f, 0.42f, 1.0f};
    style.ScaleAllSizes(uiScale);
    return heading;
}

bool cameraPanel(Display& display, Simulation& sim, unsigned i, ImVec2 pos, ImVec2 size) {
    ImGui::SetCursorScreenPos(pos);
    const auto id = static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(display.imageView(i)));
    auto* draw = ImGui::GetWindowDrawList();
    bool changed = false;
    char leftLabel[108];
    const char* label = "B   Fixed camera";
    if (i == 0) {
        ImGui::InvisibleButton("##left-camera-orbit", size, ImGuiButtonFlags_MouseButtonLeft);
        draw->AddImage(id, pos, {pos.x + size.x, pos.y + size.y});
        const bool hovered = ImGui::IsItemHovered();
        if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            changed = sim.resumeLeftOrbit();
        } else {
            if (hovered) changed = sim.zoomLeft(ImGui::GetIO().MouseWheel);
            if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                const ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
                ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
                constexpr float turn = 2.0f * std::numbers::pi_v<float>;
                changed |= sim.orbitLeft(-turn * delta.x / size.x, std::numbers::pi_v<float> * delta.y / size.y);
            }
        }
        if (hovered || ImGui::IsItemActive())
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        const bool modified = sim.isLeftOrbitManual() || sim.leftZoom() != 1.0f;
        const char* pose = sim.isLeftOrbitManual() ? "Manual" : "Orbit";
        const char* hint = modified ? "  /  Double-click or R to reset" : "  /  Drag to rotate, scroll to zoom";
        std::snprintf(leftLabel, sizeof(leftLabel), "A   %s   %.2fx%s", pose, sim.leftZoom(), hint);
        if (ImGui::CalcTextSize(leftLabel).x + 2.0f * ImGui::GetFontSize() > size.x)
            std::snprintf(leftLabel, sizeof(leftLabel), "A   %s   %.2fx", pose, sim.leftZoom());
        label = leftLabel;
    } else {
        ImGui::Image(id, size);
    }
    const float em = ImGui::GetFontSize();
    const ImVec2 textPos{pos.x + em * 0.8f, pos.y + em * 0.6f};
    const ImVec2 labelSize = ImGui::CalcTextSize(label);
    draw->AddRectFilled({textPos.x - em * 0.42f, textPos.y - em * 0.18f},
                        {textPos.x + labelSize.x + em * 0.42f, textPos.y + labelSize.y + em * 0.18f},
                        IM_COL32(12, 16, 20, 210), 3.0f);
    draw->AddText(textPos, IM_COL32(239, 243, 246, 255), label);
    return changed;
}

void sameLineIfFits(float nextWidth) {
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + nextWidth <= right)
        ImGui::SameLine();
}

bool shortcut(ImGuiKey key) {
    return ImGui::IsKeyPressed(key, false) && !ImGui::GetIO().WantTextInput &&
           !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
}

template<class T, size_t N>
bool selectOption(const char* id, T& current, const char* const (&labels)[N], float width, const char* hint) {
    int index = static_cast<int>(current);
    ImGui::SetNextItemWidth(width);
    const bool changed = ImGui::Combo(id, &index, labels, int(N));
    ImGui::SetItemTooltip("%s", hint);
    if (changed) current = static_cast<T>(index);
    return changed;
}

void controlsAndImages(Controls& ui, Display& display, Simulation& sim, ImFont* heading) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::Begin("Froxel Fluids", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                           ImGuiWindowFlags_NoSavedSettings);
    const char* modes[] = {"1  U   Uniform fine grid", "2  W   Coarse world grid",
                           "3  HA   Regenerated detail", "4  HB   Transported detail"};
    const char* views[] = {"Smoke", "Opacity", "Density slice"};
    const float em = ImGui::GetFontSize();

    if (shortcut(ImGuiKey_P)) ui.presenting = !ui.presenting;
    if (shortcut(ImGuiKey_R)) ui.imageDirty |= sim.resumeLeftOrbit();
    for (int i = 0; i < IM_ARRAYSIZE(modes); ++i) {
        if (!shortcut(static_cast<ImGuiKey>(ImGuiKey_1 + i))) continue;
        ui.mode = static_cast<Mode>(i);
        ui.imageDirty = true;
    }
    bool togglePlayback = shortcut(ImGuiKey_Space);

    ImGui::PushFont(heading);
    ImGui::TextUnformatted("Two views of one smoke plume");
    ImGui::PopFont();
    const char* panelToggle = ui.presenting ? "Controls  [P]" : "Present  [P]";
    const float buttonWidth = ImGui::CalcTextSize(panelToggle).x + 2.0f * ImGui::GetStyle().FramePadding.x;
    const float contentRight = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectSize().x + buttonWidth + ImGui::GetStyle().ItemSpacing.x <= ImGui::GetContentRegionAvail().x)
        ImGui::SameLine(contentRight - buttonWidth);
    if (ImGui::Button(panelToggle, {buttonWidth, 0.0f})) ui.presenting = !ui.presenting;

    if (ui.presenting) {
        ImGui::TextDisabled("%s   /   %s%s", modes[static_cast<int>(ui.mode)],
                            views[static_cast<int>(ui.settings.viewMode)],
                            (ui.running != togglePlayback) ? "" : "   /   Paused");
    } else {
        ui.imageDirty |= selectOption("##Simulation", ui.mode, modes, 15.0f * em, "Smoke density source for both cameras");
        sameLineIfFits(8.2f * em);
        ui.imageDirty |= selectOption("##View", ui.settings.viewMode, views, 8.2f * em, "Smoke or a diagnostic view");
        sameLineIfFits(4.3f * em);
        if (ImGui::Button(ui.running ? "Pause" : "Resume", {4.3f * em, 0})) togglePlayback = true;
        ImGui::SetItemTooltip("Space");
        sameLineIfFits(3.4f * em);
        ImGui::BeginDisabled(ui.running);
        ui.step |= ImGui::Button("Step", {3.4f * em, 0});
        ImGui::EndDisabled();
        sameLineIfFits(9.5f * em);
        ImGui::TextDisabled("Step %u   |   %.0f FPS", sim.frame(), ImGui::GetIO().Framerate);

        ImGui::SetNextItemWidth(8.5f * em);
        if (ui.settings.viewMode == ViewMode::DensitySlice) {
            int slice = static_cast<int>(ui.settings.sliceIndex);
            if (ImGui::SliderInt("Depth slice", &slice, 0, static_cast<int>(sim.slices()) - 1, "%d",
                                 ImGuiSliderFlags_AlwaysClamp)) {
                ui.settings.sliceIndex = static_cast<uint32_t>(slice);
                ui.imageDirty = true;
            }
        } else {
            ui.imageDirty |= ImGui::SliderFloat("Extinction", &ui.settings.extinction, 0.05f, 4.0f, "%.2f",
                                                 ImGuiSliderFlags_AlwaysClamp);
            if (ui.settings.viewMode == ViewMode::Smoke) {
                sameLineIfFits(6.5f * em);
                ui.imageDirty |= ImGui::Checkbox("Ground", &ui.settings.showFloor);
                sameLineIfFits(9.0f * em);
                ui.imageDirty |= ImGui::Checkbox("Directional light", &ui.settings.singleScattering);
            }
        }
    }
    if (togglePlayback) ui.running = !ui.running;

    ImGui::Separator();
    const float gutter = ImGui::GetStyle().ItemSpacing.x;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 space = ImGui::GetContentRegionAvail();
    const float panelWidth = std::max(1.0f, (space.x - gutter) * 0.5f);
    const float aspect = float(sim.image(0).width()) / float(sim.image(0).height());
    const float w = std::min(panelWidth, std::max(1.0f, space.y) * aspect);
    const ImVec2 size{w, w / aspect};
    const float top = origin.y + std::max(0.0f, (space.y - size.y) * 0.5f);
    const float mid = origin.x + panelWidth;
    ui.imageDirty |= cameraPanel(display, sim, 0, {mid - w, top}, size);
    cameraPanel(display, sim, 1, {mid + gutter, top}, size);
    ImGui::End();
}

void smokeTestFrame(Controls& controls, uint32_t presented, uint32_t slices) {
    controls.mode = static_cast<Mode>(presented % 4);
    controls.settings.viewMode = static_cast<ViewMode>(presented / 4);
    controls.settings.sliceIndex = (presented % 4) * (slices - 1) / 3;
    controls.settings.extinction = 0.45f + 0.2f * float(presented);
    controls.settings.showFloor = (presented % 2) == 0;
    controls.settings.singleScattering = (presented % 3) == 0;
    controls.step = presented == 2;
}

int run(const Options& opts) {
    GlfwSession glfw;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    if (opts.presentation && !opts.smokeTest) glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    int workX = 0, workY = 0, workWidth = 1280, workHeight = 800;
    if (auto* monitor = glfwGetPrimaryMonitor())
        glfwGetMonitorWorkarea(monitor, &workX, &workY, &workWidth, &workHeight);
    int width = std::clamp(workWidth - 48, 740, 1280);
    int height = std::clamp(workHeight - 72, 420, 760);
#ifdef FF_POOL_X11
    if (opts.presentation && !opts.smokeTest) {
        glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
        glfwWindowHint(GLFW_POSITION_X, workX);
        glfwWindowHint(GLFW_POSITION_Y, workY);
        width = workWidth;
        height = workHeight;
    }
#endif
    std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(width, height, "Froxel Fluids", nullptr, nullptr), glfwDestroyWindow);
    if (!window) throw std::runtime_error("Could not open the viewer window");
    if (opts.presentation) glfwFocusWindow(window.get());
    glfwSetWindowSizeLimits(window.get(), 740, 420, GLFW_DONT_CARE, GLFW_DONT_CARE);
    auto ctx = ff::gpu::GpuContext::create();
    ff::viewer::PlaybackClock clock;
    Simulation simulation(ctx, opts.image, opts.image, static_cast<float>(clock.timestep),
                          ff::viewer::SimulationPreset::Comparison, opts.quality);
    simulation.setObstacles(opts.obstacles);
    Display display(ctx, window.get(), simulation.image(0), simulation.image(1));
    ImFont* heading = styleViewer(window.get());
    Controls controls;
    controls.presenting = opts.presentation;
    controls.settings.sliceIndex = simulation.slices() / 2;

    uint32_t presented = 0;
    while (!glfwWindowShouldClose(window.get()) && (!opts.frames || presented < opts.frames)) {
        glfwPollEvents();
        wgpuInstanceProcessEvents(ctx.instance());
        if (!ctx.errors().empty()) throw std::runtime_error(ctx.errors().front());
        if (opts.smokeTest) {
            if (presented == 3 || presented == 4 || presented == 9 || presented == 10)
                ImGui::GetIO().AddKeyEvent(ImGuiKey_P, presented == 3 || presented == 9);
            if (presented >= 1 && presented <= 8)
                ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, (presented % 2) == 1);
        }
        if (!display.beginFrame()) {
            clock.reset();
            glfwWaitEventsTimeout(0.05);
            continue;
        }
        controls.step = false;
        if (opts.smokeTest) smokeTestFrame(controls, presented, simulation.slices());
        controlsAndImages(controls, display, simulation, heading);
        if (shortcut(ImGuiKey_Escape)) glfwSetWindowShouldClose(window.get(), GLFW_TRUE);
        if (opts.smokeTest && controls.presenting != (opts.presentation != (presented >= 3 && presented < 9)))
            throw std::runtime_error("Presentation keyboard control failed");
        const uint32_t before = simulation.frame();
        const unsigned steps = opts.smokeTest ? unsigned(controls.running || controls.step) :
            clock.steps(glfwGetTime(), controls.running, controls.step);
        for (unsigned n = 0; n < steps; ++n) simulation.step();
        const bool advancesInTest = presented != 1 && presented != 5 && presented != 6;
        if (opts.smokeTest && simulation.frame() != before + uint32_t(advancesInTest))
            throw std::runtime_error("Viewer pause/single-step frame check failed");
        const bool refresh = steps != 0 || controls.imageDirty || opts.smokeTest;
        if (refresh) simulation.draw(controls.mode, controls.settings);
        display.present(refresh);
        controls.imageDirty = false;
        ++presented;
        if (opts.smokeTest && presented == 4) glfwSetWindowSize(window.get(), 920, 460);
        if (opts.smokeTest && presented == 8) glfwSetWindowSize(window.get(), width, height);
#ifdef FF_POOL_X11
        //X11 readback has no vsync, Wake early for input, otherwise wait for new smoke
        if (!opts.smokeTest && (!opts.frames || presented < opts.frames)) {
            const bool clicking = ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
                                  ImGui::IsMouseReleased(ImGuiMouseButton_Left);
            const double delay = controls.running ? clock.untilNextStep(glfwGetTime()) : (clicking ? 0.01 : 0.25);
            if (delay > 0.0) glfwWaitEventsTimeout(delay);
        }
#endif
    }
    wgpuDevicePoll(ctx.device(), true, nullptr);
    wgpuInstanceProcessEvents(ctx.instance());
    if (!ctx.errors().empty()) throw std::runtime_error(ctx.errors().front());
    if (opts.frames && presented < opts.frames) throw std::runtime_error("Viewer closed before completing the requested frames");
    std::printf("Presented %u frames, %u simulation steps (%.2f s) on %s (%s). WebGPU errors: 0.\n",
                presented, simulation.frame(), simulation.frame() * clock.timestep, ctx.info().name.c_str(),
                ctx.info().backend.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opts = options(argc, argv);
        if (opts.help) {
            std::puts("froxel_viewer [--presentation] [--image N] [--quality Q] [--no-obstacles] [--frames N | --smoke-test]\n"
                      "--no-obstacles removes the ball in the plume and the car driving through the smoke.\n"
                      "--quality Q scales the simulation grids (0.25..3, default 1.6; 1 = world 48^3, froxels 72x72x52).\n"
                      "--image N sets the render size per camera in pixels (64..4096, default 640).\n"
                      "P toggles controls. Space pauses. Keys 1-4 select U, W, HA or HB. Esc exits.\n"
                      "Left view: drag to orbit, scroll to zoom, double-click or press R to reset.\n"
                      "--presentation starts maximized with the controls hidden. --frames exits after N frames.\n"
                      "--smoke-test exercises modes, pause, step, presentation shortcuts and resizing.");
            return 0;
        }
        return run(opts);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "froxel_viewer: %s\n", e.what());
        return 1;
    }
}
