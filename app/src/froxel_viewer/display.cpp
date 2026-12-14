#include "display.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_wgpu.h>

#include <array>
#include <stdexcept>

namespace ff::viewer {
namespace {

using RenderPass = gpu::Handle<WGPURenderPassEncoder, wgpuRenderPassEncoderRelease>;

constexpr auto displayShader = R"WGSL(
@group(0) @binding(0) var<storage, read> radiance: array<f32>;
@group(0) @binding(1) var image: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(image);
    if (any(id.xy >= size)) { return; }
    let gray = pow(clamp(radiance[id.y * size.x + id.x], 0.0, 1.0), 1.0 / 2.2);
    textureStore(image, id.xy, vec4<f32>(gray, gray, gray, 1.0));
}
)WGSL";

gpu::ComputePipeline conversionPipeline(WGPUDevice device) {
    WGPUShaderSourceWGSL source{};
    source.chain.sType = WGPUSType_ShaderSourceWGSL;
    source.code = gpu::sv(displayShader);
    WGPUShaderModuleDescriptor sd{};
    sd.nextInChain = &source.chain;
    gpu::ShaderModule module(wgpuDeviceCreateShaderModule(device, &sd));
    WGPUComputePipelineDescriptor pd{};
    pd.label = gpu::sv("viewer: convert linear radiance");
    pd.compute.module = module.get();
    pd.compute.entryPoint = gpu::sv("main");
    gpu::ComputePipeline pipeline(wgpuDeviceCreateComputePipeline(device, &pd));
    if (!pipeline) throw std::runtime_error("Could not initialize the display shader");
    return pipeline;
}

struct CameraImage {
    gpu::Texture texture;
    gpu::TextureView view;
    gpu::BindGroup bindings;
    uint32_t width = 0, height = 0;

    void create(WGPUDevice device, WGPUBindGroupLayout layout, const render::RenderTarget& source) {
        width = source.width();
        height = source.height();
        WGPUTextureDescriptor td{};
        td.label = gpu::sv("viewer camera image");
        td.size = {width, height, 1};
        td.dimension = WGPUTextureDimension_2D;
        td.format = WGPUTextureFormat_RGBA8Unorm;
        td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_StorageBinding;
        td.sampleCount = td.mipLevelCount = 1;
        texture.reset(wgpuDeviceCreateTexture(device, &td));
        if (!texture) throw std::runtime_error("Could not create camera display texture");
        view.reset(wgpuTextureCreateView(texture.get(), nullptr));
        if (!view) throw std::runtime_error("Could not create camera display view");
        WGPUBindGroupEntry entries[2]{};
        entries[0].binding = 0;
        entries[0].buffer = source.buffer().get();
        entries[0].size = uint64_t(width) * height * sizeof(float);
        entries[1].binding = 1;
        entries[1].textureView = view.get();
        WGPUBindGroupDescriptor gd{};
        gd.layout = layout;
        gd.entryCount = 2;
        gd.entries = entries;
        bindings.reset(wgpuDeviceCreateBindGroup(device, &gd));
        if (!bindings) throw std::runtime_error("Could not bind camera display texture");
    }
};

} // namespace

struct Display::Impl {
    const gpu::GpuContext& ctx;
    gpu::ComputePipeline conversion;
    std::array<CameraImage, 2> images;
    std::unique_ptr<FrameOutput> output;
    WGPUTextureView frameView = nullptr;
    WGPUTextureFormat format = WGPUTextureFormat_Undefined;
    bool glfwBackend = false;

    Impl(const gpu::GpuContext& context, GLFWwindow* win)
        : ctx(context), conversion(conversionPipeline(ctx.device())), output(FrameOutput::create(ctx, win)) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImGui::StyleColorsDark();
    }

    ~Impl() {
        if (format != WGPUTextureFormat_Undefined) ImGui_ImplWGPU_Shutdown();
        if (glfwBackend) ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

    void configureBackend() {
        if (format == output->format) return;
        if (format != WGPUTextureFormat_Undefined) ImGui_ImplWGPU_Shutdown();
        format = WGPUTextureFormat_Undefined;
        ImGui_ImplWGPU_InitInfo info;
        info.Device = ctx.device();
        info.RenderTargetFormat = output->format;
        if (!ImGui_ImplWGPU_Init(&info)) throw std::runtime_error("Dear ImGui WebGPU initialization failed");
        format = output->format;
    }
};

Display::Display(const gpu::GpuContext& ctx, GLFWwindow* window, const render::RenderTarget& a,
                 const render::RenderTarget& b)
    : impl_(std::make_unique<Impl>(ctx, window)) {
    impl_->glfwBackend = ImGui_ImplGlfw_InitForOther(window, true);
    if (!impl_->glfwBackend) throw std::runtime_error("Dear ImGui GLFW initialization failed");
    impl_->configureBackend();
    gpu::BindGroupLayout layout(wgpuComputePipelineGetBindGroupLayout(impl_->conversion.get(), 0));
    impl_->images[0].create(ctx.device(), layout.get(), a);
    impl_->images[1].create(ctx.device(), layout.get(), b);
}

Display::~Display() = default;

bool Display::beginFrame() {
    auto& output = *impl_->output;
    int width, height;
    glfwGetFramebufferSize(output.window, &width, &height);
    if (width <= 0 || height <= 0 || glfwGetWindowAttrib(output.window, GLFW_ICONIFIED)) return false;
    impl_->frameView = output.acquire(width, height);
    if (!impl_->frameView) return false;
    impl_->configureBackend();
    ImGui_ImplWGPU_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    return true;
}

WGPUTextureView Display::imageView(unsigned cameraIndex) const {
    return impl_->images.at(cameraIndex).view.get();
}

void Display::present(bool refreshImages) {
    auto& state = *impl_;
    ImGui::Render();
    WGPUCommandEncoderDescriptor ed{};
    gpu::CommandEncoder encoder(wgpuDeviceCreateCommandEncoder(state.ctx.device(), &ed));
    if (refreshImages) {
        WGPUComputePassDescriptor cd{};
        cd.label = gpu::sv("viewer: convert camera images");
        gpu::ComputePassEncoder compute(wgpuCommandEncoderBeginComputePass(encoder.get(), &cd));
        wgpuComputePassEncoderSetPipeline(compute.get(), state.conversion.get());
        for (const auto& image : state.images) {
            wgpuComputePassEncoderSetBindGroup(compute.get(), 0, image.bindings.get(), 0, nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(compute.get(), (image.width + 7) / 8, (image.height + 7) / 8, 1);
        }
        wgpuComputePassEncoderEnd(compute.get());
    }

    WGPURenderPassColorAttachment color{};
    color.view = state.frameView;
    color.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp = WGPULoadOp_Clear;
    color.storeOp = WGPUStoreOp_Store;
    color.clearValue = {0.05, 0.06, 0.08, 1.0};
    WGPURenderPassDescriptor pd{};
    pd.label = gpu::sv("viewer: compose cameras and controls");
    pd.colorAttachmentCount = 1;
    pd.colorAttachments = &color;
    RenderPass pass(wgpuCommandEncoderBeginRenderPass(encoder.get(), &pd));
    ImGui_ImplWGPU_RenderDrawData(ImGui::GetDrawData(), pass.get());
    wgpuRenderPassEncoderEnd(pass.get());
    state.output->submit(encoder.get());
    state.frameView = nullptr;
}

} // namespace ff::viewer
