# Froxel Fluids

Hybrid smoke simulation: a coarse world grid (Stable Fluids) plus a camera-aligned froxel grid for fine detail. Research focus: transporting the simulated detail state between camera frusta when the camera moves.

Computer Graphics Project, University of Tübingen, Group G04.

Research and tech stack: see [planning/](planning/).

Status (2026-11-19): C++20 + WebGPU, built with CMake from the repository root. Layout and versions: [planning/tech-stack.md](planning/tech-stack.md).

| Folder | What | Owner |
|---|---|---|
| [world_solver/](world_solver/) | W1 world grid, Stable Fluids: CPU reference `ff_world` (C++ port of the Rust prototype) and GPU solver `ff_world_solver` on a MAC grid, world fields as 3D textures `ff_world_gpu` | Jonas |
| [froxel_grid/](froxel_grid/README.md) | W2 camera/grid geometry, geometric history, GPU density sampling | Andreas |
| [turbulence_synthesis/](turbulence_synthesis/) | W5 procedural sub-grid detail per camera, CPU reference and GPU | |
| [gpu/](gpu/README.md) | shared WebGPU infrastructure `ff_gpu` | |
| [detail_transport/](detail_transport/) | W6 detail layer transport between frusta, CPU and GPU (`ff_transport_gpu`) | |
| [froxel_render/](froxel_render/) | W3 ray marching of the froxel density | Andreas |
| [app/](app/README.md) | `froxel_app`, the integrated pipeline | |

```
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
./build/world_solver/world_demo
./build/app/froxel_app --out out
```

Without `ff_gpu`, only the CPU solver in `world_solver/` is built; the root CMake skips the other modules with a warning.

On Windows with MinGW, put the compiler's `bin` folder first on `PATH` before running the tests, otherwise they fail with `0xc0000139` (wrong `libstdc++` DLL).
