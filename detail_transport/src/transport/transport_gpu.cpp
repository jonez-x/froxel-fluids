#include "transport/transport_gpu.hpp"

#include "gpu/buffer.hpp"
#include "gpu/compute.hpp"
#include "gpu/froxel_history.hpp"

#include <ff_transport_shaders.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ff::transport {

namespace {

constexpr uint32_t kHasDensity = 1;
constexpr uint32_t kHasDetail = 2;

struct alignas(16) TransportUniform {
    camera::HistoryUniform history;
    float dt = 0.0f;
    float decay = 1.0f;
    float sourceScale = 1.0f;
    uint32_t flags = 0;
};

static_assert(std::is_standard_layout_v<TransportUniform>);
static_assert(sizeof(TransportUniform) == 352);
static_assert(offsetof(TransportUniform, dt) == 336);
static_assert(offsetof(TransportUniform, decay) == 340);
static_assert(offsetof(TransportUniform, flags) == 348);

bool matches(gpu::Extent3D size, const camera::FroxelGrid& grid) {
    return size.x == grid.nx && size.y == grid.ny && size.z == grid.nz;
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void checkInputVolume(const gpu::GpuContext& ctx, const gpu::FloatVolume& volume, const gpu::FloatVolume& output,
                      const camera::FroxelGrid& grid, const std::string& name) {
    volume.validate(ctx, WGPUTextureUsage_TextureBinding);
    require(matches(volume.size(), grid), name + " size must match the current froxel grid");
    require(volume.texture() != output.texture(), name + " and output must not be the same volume");
}

std::vector<gpu::BindingKind> bindingLayout() {
    std::vector<gpu::BindingKind> layout;
    layout.push_back(gpu::BindingKind::Uniform);
    layout.push_back(gpu::BindingKind::Texture3D);
    layout.push_back(gpu::BindingKind::Texture3D);
    layout.push_back(gpu::BindingKind::Texture3D);
    layout.push_back(gpu::BindingKind::Texture3D);
    layout.push_back(gpu::BindingKind::Texture3D);
    layout.push_back(gpu::BindingKind::ReadOnlyStorage);
    layout.push_back(gpu::BindingKind::StorageTexture3D);
    return layout;
}

}

struct GpuTransport::Impl {
    WGPUDevice owner;
    gpu::ComputeProgram program;
    gpu::FloatVolume emptyDensity;
    gpu::GpuBuffer emptyDetail;

    explicit Impl(const gpu::GpuContext& ctx)
        : owner(ctx.device()),
          program(ctx, "detail_transport", gpu::withFroxelHistory(transport_shaders::transport_wgsl), bindingLayout()),
          emptyDensity(ctx, {1, 1, 1}, "detail transport empty density"),
          emptyDetail(ctx, 16, WGPUBufferUsage_Storage, "detail transport empty detail") {}
};

GpuTransport::GpuTransport(const gpu::GpuContext& ctx) : impl_(std::make_unique<Impl>(ctx)) {}

GpuTransport::~GpuTransport() = default;
GpuTransport::GpuTransport(GpuTransport&&) noexcept = default;
GpuTransport& GpuTransport::operator=(GpuTransport&&) noexcept = default;

void GpuTransport::encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder,
                          const camera::CameraHistory& history, const Settings& s, const GpuFroxelFields& fields,
                          const gpu::FloatVolume& previous, gpu::FloatVolume& output, gpu::GpuTimer* timer) const {
    require(impl_ != nullptr, "detail transport was moved from");
    require(ctx.device() == impl_->owner, "detail transport belongs to another GPU context");
    require(std::isfinite(s.dt) && std::isfinite(s.decay) && std::isfinite(s.sourceScale),
            "transport settings must be finite");

    const camera::FroxelGrid& grid = history.current().grid;

    output.validate(ctx, WGPUTextureUsage_StorageBinding);
    require(matches(output.size(), grid), "output size must match the current froxel grid");

    previous.validate(ctx, WGPUTextureUsage_TextureBinding);
    require(previous.texture() != output.texture(), "previous and output must not be the same volume");
    if (history.hasHistory()) {
        require(matches(previous.size(), history.previous()->grid), "previous size must match the previous froxel grid");
    }

    for (int axis = 0; axis < 3; ++axis) {
        require(fields.velocity[axis] != nullptr, "all three velocity volumes are required");
        checkInputVolume(ctx, *fields.velocity[axis], output, grid, "velocity");
    }

    const gpu::FloatVolume* density = &impl_->emptyDensity;
    if (fields.worldDensity != nullptr) {
        checkInputVolume(ctx, *fields.worldDensity, output, grid, "world density");
        density = fields.worldDensity;
    }

    const uint64_t detailBytes = uint64_t(grid.nx) * grid.ny * grid.nz * sizeof(float) * 4;
    gpu::Binding detailBinding = gpu::Binding::of(impl_->emptyDetail);
    if (fields.detailVelocity != nullptr) {
        require(fields.detailVelocity->size() >= detailBytes, "detail velocity needs one vec4 per current froxel");
        detailBinding = gpu::Binding{fields.detailVelocity->get(), detailBytes, nullptr};
    }

    TransportUniform data;
    data.history = camera::makeHistoryUniform(history);
    data.dt = s.dt;
    data.decay = s.decay;
    data.sourceScale = s.sourceScale;
    if (fields.worldDensity != nullptr) {
        data.flags |= kHasDensity;
    }
    if (fields.detailVelocity != nullptr) {
        data.flags |= kHasDetail;
    }

    const gpu::GpuBuffer uniform(ctx, sizeof(data), WGPUBufferUsage_Uniform, "detail transport uniform");
    uniform.write(ctx, &data, sizeof(data));

    const gpu::Binding bindings[] = {
        gpu::Binding::of(uniform),
        gpu::Binding::of(previous.view()),
        gpu::Binding::of(fields.velocity[0]->view()),
        gpu::Binding::of(fields.velocity[1]->view()),
        gpu::Binding::of(fields.velocity[2]->view()),
        gpu::Binding::of(density->view()),
        detailBinding,
        gpu::Binding::of(output.view()),
    };

    impl_->program.encode(ctx, encoder, bindings, gpu::workgroups(output.size()), timer);
}

void GpuTransport::dispatch(const gpu::GpuContext& ctx, const camera::CameraHistory& history, const Settings& s,
                            const GpuFroxelFields& fields, const gpu::FloatVolume& previous, gpu::FloatVolume& output,
                            gpu::GpuTimer* timer) const {
    gpu::submit(ctx, "detail transport", [&](WGPUCommandEncoder encoder) {
        encode(ctx, encoder, history, s, fields, previous, output, timer);
    });
}

}
