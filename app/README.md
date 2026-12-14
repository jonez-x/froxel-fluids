# app/: the integrated program

`froxel_app` runs the whole pipeline on the GPU, one fixed time step per frame, with two scripted cameras
(A orbits the plume, B stands still):

1. world step: Stable Fluids on a MAC grid (`world_solver/`, `ff_world_solver`)
2. world density and velocity at the froxel centers of each camera (`FroxelWorldSampler`)
3. turbulence synthesis: detail velocity per froxel from the solver's vorticity (`turbulence_synthesis/`)
4. detail transport: the detail layer is carried from the previous frustum (`detail_transport/`, `ff_transport_gpu`)
5. compose: fine density = max(world density + detail, 0)
6. ray march (`froxel_render/`)

Each camera is rendered twice, `world` (step 2 only) and `hybrid` (step 5), so the detail layer can be compared.

```
./build/app/froxel_app --out out --frames 240 --png-every 60
```

Output: `cam<A|B>_<world|hybrid>_f<frame>.png` and `froxel_app_summary.txt`. Options: `--help`.
GPU times per stage need the timestamp period, see `FF_GPU_TIMESTAMP_PERIOD_NS` in `../gpu/README.md`.

## Viewer

`froxel_viewer` shows the same pipeline for one camera in a window (raylib):

```
./build/app/froxel_viewer
```

The simulation starts with the Start button; the window closes only with its close button.
Drag with the left mouse button to orbit, mouse wheel to zoom, `H` toggles hybrid / world only,
`Space` pauses the simulation.
