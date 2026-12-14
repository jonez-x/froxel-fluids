#pragma once

#include "camera/history.hpp"
#include "gpu/buffer.hpp"
#include "gpu/float_volume.hpp"
#include "gpu/timer.hpp"
#include "transport/transport.hpp"

#include <memory>

namespace ff::transport {

struct GpuFroxelFields {
    const gpu::FloatVolume* velocity[3] = {nullptr, nullptr, nullptr};
    const gpu::FloatVolume* worldDensity = nullptr;
    const gpu::GpuBuffer* detailVelocity = nullptr;
};

class GpuTransport {
public:
    explicit GpuTransport(const gpu::GpuContext& ctx);
    ~GpuTransport();
    GpuTransport(GpuTransport&&) noexcept;
    GpuTransport& operator=(GpuTransport&&) noexcept;

    void encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const camera::CameraHistory& history,
                const Settings& s, const GpuFroxelFields& fields, const gpu::FloatVolume& previous,
                gpu::FloatVolume& output, gpu::GpuTimer* timer = nullptr) const;

    void dispatch(const gpu::GpuContext& ctx, const camera::CameraHistory& history, const Settings& s,
                  const GpuFroxelFields& fields, const gpu::FloatVolume& previous, gpu::FloatVolume& output,
                  gpu::GpuTimer* timer = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
