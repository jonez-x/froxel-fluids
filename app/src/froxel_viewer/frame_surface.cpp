#include "display.hpp"

#include <GLFW/glfw3.h>
#include <glfw3webgpu.h>
#include <webgpu/wgpu.h>
#include <algorithm>
#include <stdexcept>

namespace ff::viewer {

struct SurfaceOutput final : FrameOutput {
    gpu::Handle<WGPUSurface, wgpuSurfaceRelease> surface;
    WGPUCompositeAlphaMode alphaMode = WGPUCompositeAlphaMode_Auto;
    int configuredWidth = 0, configuredHeight = 0;
    WGPUSubmissionIndex previousSubmission = 0;
    bool reconfigure = true;

    SurfaceOutput(const gpu::GpuContext& context, GLFWwindow* win) : FrameOutput(context, win) { createSurface(); }

    ~SurfaceOutput() override {
        frameView.reset();
        frameTexture.reset();
        if (surface && configuredWidth > 0) wgpuSurfaceUnconfigure(surface.get());
    }

    void createSurface() {
        if (surface && configuredWidth > 0) wgpuSurfaceUnconfigure(surface.get());
        configuredWidth = configuredHeight = 0;
        reconfigure = true;
        surface.reset(glfwCreateWindowWGPUSurface(ctx.instance(), window));
        if (!surface) throw std::runtime_error("Could not create a WebGPU surface for the viewer window");
        WGPUSurfaceCapabilities caps{};
        if (wgpuSurfaceGetCapabilities(surface.get(), ctx.adapter(), &caps) != WGPUStatus_Success)
            throw std::runtime_error("The current GPU adapter cannot present to the viewer window");
        format = WGPUTextureFormat_Undefined;
        constexpr WGPUTextureFormat supported[] = {WGPUTextureFormat_BGRA8Unorm, WGPUTextureFormat_RGBA8Unorm,
                                                   WGPUTextureFormat_BGRA8UnormSrgb, WGPUTextureFormat_RGBA8UnormSrgb};
        for (auto candidate : supported) {
            if (caps.formatCount && std::find(caps.formats, caps.formats + caps.formatCount, candidate)
                                      != caps.formats + caps.formatCount) {
                format = candidate;
                break;
            }
        }
        alphaMode = caps.alphaModeCount ? caps.alphaModes[0] : WGPUCompositeAlphaMode_Auto;
        wgpuSurfaceCapabilitiesFreeMembers(caps);
        if (format == WGPUTextureFormat_Undefined)
            throw std::runtime_error("Surface has no supported RGBA/BGRA display format");
    }

    WGPUTextureView acquire(int width, int height) override {
        if (reconfigure || width != configuredWidth || height != configuredHeight) {
            WGPUSurfaceConfiguration config{};
            config.device = ctx.device();
            config.format = format;
            config.usage = WGPUTextureUsage_RenderAttachment;
            config.width = static_cast<uint32_t>(width);
            config.height = static_cast<uint32_t>(height);
            config.presentMode = WGPUPresentMode_Fifo;
            config.alphaMode = alphaMode;
            wgpuSurfaceConfigure(surface.get(), &config);
            configuredWidth = width;
            configuredHeight = height;
            reconfigure = false;
        }
        WGPUSurfaceTexture acquired{};
        wgpuSurfaceGetCurrentTexture(surface.get(), &acquired);
        gpu::Texture texture(acquired.texture);
        switch (acquired.status) {
        case WGPUSurfaceGetCurrentTextureStatus_Timeout:
            return nullptr;
        case WGPUSurfaceGetCurrentTextureStatus_Outdated:
            reconfigure = true;
            return nullptr;
        case WGPUSurfaceGetCurrentTextureStatus_Lost:
            texture.reset();
            createSurface();
            return nullptr;
        case WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal:
            reconfigure = true;
            break;
        case WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal:
            break;
        default:
            throw std::runtime_error("Could not acquire the next surface texture (WebGPU status "
                                     + std::to_string(acquired.status) + ")");
        }
        frameTexture = std::move(texture);
        if (!frameTexture) throw std::runtime_error("Acquired an empty surface texture");
        frameView.reset(wgpuTextureCreateView(frameTexture.get(), nullptr));
        if (!frameView) throw std::runtime_error("Could not create the surface texture view");
        return frameView.get();
    }

    void submit(WGPUCommandEncoder encoder) override {
        gpu::CommandBuffer commands(wgpuCommandEncoderFinish(encoder, nullptr));
        const auto batch = commands.get();
        const auto submission = wgpuQueueSubmitForIndex(ctx.queue(), 1, &batch);
        const auto status = wgpuSurfacePresent(surface.get());
        frameView.reset();
        frameTexture.reset();
        if (status != WGPUStatus_Success) throw std::runtime_error("Could not present the current surface texture");
        
        if (previousSubmission) wgpuDevicePoll(ctx.device(), true, &previousSubmission);
        previousSubmission = submission;
    }
};

std::unique_ptr<FrameOutput> FrameOutput::create(const gpu::GpuContext& ctx, GLFWwindow* window) {
    return std::make_unique<SurfaceOutput>(ctx, window);
}

} // namespace ff::viewer
