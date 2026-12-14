#pragma once

#include "render/froxel_renderer.hpp"

#include <memory>

struct GLFWwindow;

namespace ff::viewer {

struct FrameOutput {
    static std::unique_ptr<FrameOutput> create(const gpu::GpuContext& ctx, GLFWwindow* window);
    virtual ~FrameOutput() = default;
    virtual WGPUTextureView acquire(int width, int height) = 0;
    virtual void submit(WGPUCommandEncoder encoder) = 0;

    FrameOutput(const gpu::GpuContext& context, GLFWwindow* win) : ctx(context), window(win) {}
    const gpu::GpuContext& ctx;
    GLFWwindow* window;
    WGPUTextureFormat format = WGPUTextureFormat_Undefined;
    gpu::Texture frameTexture;
    gpu::TextureView frameView;
};

class Display {
public:
    Display(const gpu::GpuContext& ctx, GLFWwindow* window, const render::RenderTarget& a,
            const render::RenderTarget& b);
    ~Display();
    Display(const Display&) = delete;
    Display& operator=(const Display&) = delete;

    bool beginFrame();
    WGPUTextureView imageView(unsigned cameraIndex) const;
    void present(bool refreshImages);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ff::viewer
