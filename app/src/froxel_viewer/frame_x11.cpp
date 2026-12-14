#include "display.hpp"
#include "gpu/verify.hpp"

#include <GLFW/glfw3.h>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#include <X11/Xutil.h>

namespace ff::viewer {
namespace {

struct FreeXImage {
    void operator()(XImage* image) const { XDestroyImage(image); }
};

unsigned long channelPixel(unsigned char channel, unsigned long mask) {
    if (!mask) return 0;
    const unsigned long lowBit = mask & (~mask + 1);
    const unsigned long maximum = mask / lowBit;
    return ((channel * maximum + 127) / 255 * lowBit) & mask;
}

} //namespace

struct X11Output final : FrameOutput {
    ::Display* connection = nullptr;
    Window drawable = 0;
    XWindowAttributes attributes{};
    GC graphics = nullptr;
    std::unique_ptr<XImage, FreeXImage> pixels;
    gpu::Buffer staging;
    uint32_t pitch = 0;
    uint64_t bufferSize = 0;

    X11Output(const gpu::GpuContext& context, GLFWwindow* win) : FrameOutput(context, win) {
        format = WGPUTextureFormat_BGRA8Unorm;
        connection = glfwGetX11Display();
        drawable = glfwGetX11Window(window);
        if (!connection || !drawable || !XGetWindowAttributes(connection, drawable, &attributes)
            || attributes.visual->c_class != TrueColor) {
            throw std::runtime_error("Pool viewer requires an X11 TrueColor window");
        }
        graphics = XCreateGC(connection, drawable, 0, nullptr);
        if (!graphics) throw std::runtime_error("Could not create X11 graphics context");
    }

    ~X11Output() override { XFreeGC(connection, graphics); }

    WGPUTextureView acquire(int width, int height) override {
        if (pixels && width == pixels->width && height == pixels->height) return frameView.get();
        pitch = gpu::paddedBytesPerRow(width);
        bufferSize = uint64_t(pitch) * height;
        WGPUTextureDescriptor target{};
        target.label = gpu::sv("pool viewer offscreen frame");
        target.dimension = WGPUTextureDimension_2D;
        target.size = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1};
        target.format = format;
        target.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
        target.mipLevelCount = target.sampleCount = 1;
        frameView.reset();
        frameTexture.reset(wgpuDeviceCreateTexture(ctx.device(), &target));
        if (!frameTexture) throw std::runtime_error("Could not create offscreen texture");
        frameView.reset(wgpuTextureCreateView(frameTexture.get(), nullptr));
        WGPUBufferDescriptor buffer{};
        buffer.label = gpu::sv("pool viewer X11 readback");
        buffer.size = bufferSize;
        buffer.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        staging.reset(wgpuDeviceCreateBuffer(ctx.device(), &buffer));
        if (!frameView || !staging) throw std::runtime_error("Could not create pool viewer readback resources");

        pixels.reset(XCreateImage(connection, attributes.visual, attributes.depth, ZPixmap,
                                  0, nullptr, width, height, 32, 0));
        if (!pixels) throw std::runtime_error("Could not create native X11 image");
        // XDestroyImage owns and frees this allocation.
        pixels->data = static_cast<char*>(std::calloc(size_t(height), size_t(pixels->bytes_per_line)));
        if (!pixels->data) throw std::bad_alloc();
        return frameView.get();
    }

    void submit(WGPUCommandEncoder encoder) override {
        WGPUTexelCopyTextureInfo source{};
        source.texture = frameTexture.get();
        source.aspect = WGPUTextureAspect_All;
        WGPUTexelCopyBufferInfo target{};
        target.buffer = staging.get();
        target.layout.bytesPerRow = pitch;
        target.layout.rowsPerImage = static_cast<uint32_t>(pixels->height);
        WGPUExtent3D size{static_cast<uint32_t>(pixels->width), static_cast<uint32_t>(pixels->height), 1};
        wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &target, &size);
        gpu::CommandBuffer commands(wgpuCommandEncoderFinish(encoder, nullptr));
        const auto batch = commands.get();
        wgpuQueueSubmit(ctx.queue(), 1, &batch);
        presentWindow();
    }

    void presentWindow() {
        struct Mapping { bool done = false; bool ok = false; } mapping;
        WGPUBufferMapCallbackInfo callback{};
        callback.mode = WGPUCallbackMode_AllowProcessEvents;
        callback.userdata1 = &mapping;
        callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* data, void*) {
            auto* result = static_cast<Mapping*>(data);
            result->ok = status == WGPUMapAsyncStatus_Success;
            result->done = true;
        };
        wgpuBufferMapAsync(staging.get(), WGPUMapMode_Read, 0, bufferSize, callback);
        ctx.waitUntil([&] { return mapping.done; });
        if (!mapping.ok) throw std::runtime_error("Could not map offscreen frame");
        const auto* base = static_cast<const unsigned char*>(
            wgpuBufferGetConstMappedRange(staging.get(), 0, bufferSize));
        if (!base) {
            wgpuBufferUnmap(staging.get());
            throw std::runtime_error("Offscreen frame data unavailable");
        }
        const bool bgrx = pixels->bits_per_pixel == 32 && pixels->byte_order == LSBFirst
                          && pixels->red_mask == 0xff0000 && pixels->green_mask == 0xff00
                          && pixels->blue_mask == 0xff;
        for (int y = 0; y < pixels->height; ++y) {
            const auto* row = base + size_t(y) * pitch;
            if (bgrx) {
                std::memcpy(pixels->data + size_t(y) * pixels->bytes_per_line, row, size_t(pixels->width) * 4);
            } else {
                for (int x = 0; x < pixels->width; ++x) {
                    const auto* pixel = row + size_t(x) * 4;
                    XPutPixel(pixels.get(), x, y, channelPixel(pixel[2], pixels->red_mask)
                              | channelPixel(pixel[1], pixels->green_mask) | channelPixel(pixel[0], pixels->blue_mask));
                }
            }
        }
        wgpuBufferUnmap(staging.get());
        XPutImage(connection, drawable, graphics, pixels.get(), 0, 0, 0, 0, pixels->width, pixels->height);
        XFlush(connection);
    }
};

std::unique_ptr<FrameOutput> FrameOutput::create(const gpu::GpuContext& ctx, GLFWwindow* window) {
    return std::make_unique<X11Output>(ctx, window);
}

} //namespace ff::viewer
