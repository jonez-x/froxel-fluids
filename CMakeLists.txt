cmake_minimum_required(VERSION 3.25)

# Froxel Fluids: parent project. Fetches the shared dependencies, provides the common targets the
# modules expect (glm::glm, doctest::doctest, ff_gpu) and adds the modules in dependency order:
#   froxel_grid/           W2  ff_camera, ff_froxel_gpu
#   world_solver/          W1  ff_world (CPU reference), ff_world_gpu, ff_world_solver (GPU, need froxel_grid)
#   turbulence_synthesis/  W5  ff_froxel_link, ff_detail, ff_detail_gpu
#   detail_transport/      W6  ff_transport (CPU), ff_transport_gpu
#   froxel_render/         W3  ff_render
#   app/                       froxel_app, the integrated program
project(FroxelFluids LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/dependencies.cmake)

enable_testing()

# froxel_grid, the GPU world solver and turbulence_synthesis need the shared WebGPU target ff_gpu
# (gpu/, see gpu/README.md).
add_subdirectory(gpu)

if(TARGET ff_gpu)
    add_subdirectory(froxel_grid)
    # After froxel_grid: the GPU solver (ff_world_gpu) samples world fields with ff_froxel_gpu.
    add_subdirectory(world_solver)
    add_subdirectory(turbulence_synthesis)
    add_subdirectory(detail_transport)
    add_subdirectory(froxel_render)
    add_subdirectory(app)
else()
    message(WARNING "ff_gpu is missing (see gpu/README.md): building only the CPU world solver.")
    add_subdirectory(world_solver)
endif()
