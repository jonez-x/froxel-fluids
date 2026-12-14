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
if(MINGW)
    # No MinGW runtime DLLs needed at run time, so the program also starts by double click.
    target_link_options(froxel_app PRIVATE -static)
endif()

if(COMMAND target_copy_webgpu_binaries)
    target_copy_webgpu_binaries(froxel_app)
endif()

# Smoke test: a few frames of the whole pipeline on the GPU, no images.
add_test(NAME froxel_app_smoke COMMAND froxel_app --frames 8 --png-every 0 --out "${CMAKE_CURRENT_BINARY_DIR}/smoke")

# froxel_viewer: the same pipeline for one camera in a window (raylib).
if(TARGET raylib)
    add_executable(froxel_viewer src/viewer.cpp)
    target_compile_features(froxel_viewer PRIVATE cxx_std_20)
    target_link_libraries(froxel_viewer PRIVATE ff_world_solver ff_detail_gpu ff_transport_gpu ff_render raylib)
    if(MSVC)
        target_compile_options(froxel_viewer PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(froxel_viewer PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(MINGW)
        # No MinGW runtime DLLs needed at run time, so the viewer also starts by double click.
        target_link_options(froxel_viewer PRIVATE -static)
    endif()
    if(COMMAND target_copy_webgpu_binaries)
        target_copy_webgpu_binaries(froxel_viewer)
    endif()
endif()

set(pipeline ff_world_solver ff_detail_gpu ff_transport_gpu ff_render)
if(MSVC)
    set(app_warnings /W4 /permissive- /utf-8)
else()
    set(app_warnings -Wall -Wextra -Wpedantic)
endif()
option(FF_BUILD_VIEWER "Build the interactive two-camera viewer" OFF)
if(NOT FF_BUILD_VIEWER)
    return()
endif()

include(FetchContent)
if(NOT TARGET glfw)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "Build GLFW documentation")
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "Build GLFW tests")
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "Build GLFW examples")
    set(GLFW_INSTALL OFF CACHE BOOL "Install GLFW")
    FetchContent_Declare(glfw
        URL https://codeload.github.com/glfw/glfw/tar.gz/7b6aead9fb88b3623e3b3725ebb42670cbe4c579 # 3.4
        URL_HASH SHA256=169d49096e339caabbc12e1762273c5cb9130a535a282ba46cf5c14ab6e55694)
    FetchContent_MakeAvailable(glfw)
endif()
# raylib can leave an unused X11 backend enabled in the cache.
if(WIN32 OR APPLE)
    set(GLFW_BUILD_X11 OFF)
    set(GLFW_BUILD_WAYLAND OFF)
endif()
FetchContent_Declare(glfw3webgpu
    URL https://codeload.github.com/eliemichel/glfw3webgpu/tar.gz/fdcabcc54b56b50c12c10f5317abf8ae7ac32c29 # 1.3.0-alpha
    URL_HASH SHA256=68012676768340d02dcd28a4ebcb57a558396bbc4ce73ac8566ffe151ee227bc)
FetchContent_Declare(imgui
    URL https://codeload.github.com/ocornut/imgui/tar.gz/f5befd2d29e66809cd1110a152e375a7f1981f06 # 1.91.9b
    URL_HASH SHA256=85f4ce357df05bcc331b587f01976f47fb55f19fadf477a7907289686bc3f4c8)
FetchContent_MakeAvailable(glfw3webgpu imgui)
target_compile_definitions(glfw3webgpu PRIVATE GLFW_INCLUDE_NONE)

add_library(ff_viewer_imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_wgpu.cpp)
target_include_directories(ff_viewer_imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_compile_definitions(ff_viewer_imgui PRIVATE IMGUI_IMPL_WEBGPU_BACKEND_WGPU GLFW_INCLUDE_NONE)
target_link_libraries(ff_viewer_imgui PUBLIC glfw webgpu)

set(viewer src/froxel_viewer)
add_library(ff_viewer_simulation STATIC ${viewer}/simulation.cpp)
target_link_libraries(ff_viewer_simulation PUBLIC ${pipeline})
target_compile_options(ff_viewer_simulation PRIVATE ${app_warnings})

function(add_viewer target backend)
    add_executable(${target} ${viewer}/main.cpp ${viewer}/display.cpp ${viewer}/${backend})
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${viewer}")
    target_compile_definitions(${target} PRIVATE GLFW_INCLUDE_NONE)
    target_compile_options(${target} PRIVATE ${app_warnings})
    target_link_libraries(${target} PRIVATE ff_viewer_imgui ff_viewer_simulation ${ARGN})
    target_copy_webgpu_binaries(${target})
endfunction()

add_viewer(froxel_viewer_dual frame_surface.cpp glfw3webgpu)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GLFW_BUILD_X11)
    find_package(X11 REQUIRED)
    add_viewer(froxel_viewer_pool frame_x11.cpp X11::X11)
    set_property(TARGET froxel_viewer_pool PROPERTY EXCLUDE_FROM_ALL TRUE)
    target_compile_definitions(froxel_viewer_pool PRIVATE FF_POOL_X11)
endif()
