# froxel_app: the integrated pipeline (world solver -> froxel sampling -> turbulence synthesis ->
# detail transport -> compose -> ray march). Needs every module; the root CMake adds this folder last.
foreach(required IN ITEMS ff_world_solver ff_detail_gpu ff_transport_gpu ff_render)
    if(NOT TARGET ${required})
        message(FATAL_ERROR "The app needs the ${required} target.")
    endif()
endforeach()

add_executable(froxel_app src/main.cpp)
target_compile_features(froxel_app PRIVATE cxx_std_20)
target_link_libraries(froxel_app PRIVATE ff_world_solver ff_detail_gpu ff_transport_gpu ff_render)

if(MSVC)
    target_compile_options(froxel_app PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(froxel_app PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(COMMAND target_copy_webgpu_binaries)
    target_copy_webgpu_binaries(froxel_app)
endif()

# Smoke test: a few frames of the whole pipeline on the GPU, no images.
add_test(NAME froxel_app_smoke COMMAND froxel_app --frames 8 --png-every 0 --out "${CMAKE_CURRENT_BINARY_DIR}/smoke")
