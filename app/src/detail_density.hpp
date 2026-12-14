#pragma once

#include "compose.hpp"

#include "detail/gpu_turbulence.hpp"
#include "gpu/compute.hpp"
#include "transport/transport_gpu.hpp"
#include "world/froxel_world.hpp"

namespace ff::app {

// Only the signed residual is brougt into the next frame, The renderer reads the sum
class DetailDensity {
public:
    explicit DetailDensity(const gpu::GpuContext& ctx)
        : transport_(ctx), compose_(ctx, "compose", composeWgsl,
              {gpu::BindingKind::Texture3D, gpu::BindingKind::Texture3D, gpu::BindingKind::StorageTexture3D}) {}

    void encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const camera::CameraHistory& history,
                const transport::Settings& settings, const world::FroxelWorldFields& base,
                const detail::FroxelDetail& turbulence, const gpu::FloatVolume& previous,
                gpu::FloatVolume& residual, gpu::FloatVolume& fine, gpu::GpuTimer* timer = nullptr) const {
        const transport::GpuFroxelFields fields{{&base.velocity[0], &base.velocity[1], &base.velocity[2]},
                                                &base.density, &turbulence.buffer()};
        transport_.encode(ctx, encoder, history, settings, fields, previous, residual, timer);

        const gpu::Binding bindings[] = {gpu::Binding::of(base.density.view()), gpu::Binding::of(residual.view()),
                                         gpu::Binding::of(fine.view())};
        compose_.encode(ctx, encoder, bindings, gpu::workgroups(fine.size()), timer);
    }

private:
    transport::GpuTransport transport_;
    gpu::ComputeProgram compose_;
};

}  // namespace ff::app
