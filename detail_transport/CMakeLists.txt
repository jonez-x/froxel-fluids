foreach(required IN ITEMS ff_camera glm::glm)
    if(NOT TARGET ${required})
        message(FATAL_ERROR "Detail transport needs the parent project's ${required} target.")
    endif()
endforeach()

function(ff_transport_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

add_library(ff_transport STATIC
    src/transport/transport.cpp
)
target_compile_features(ff_transport PUBLIC cxx_std_20)
target_include_directories(ff_transport PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ff_transport PUBLIC ff_camera glm::glm)
ff_transport_warnings(ff_transport)

if(TARGET ff_froxel_gpu AND TARGET ff_gpu)
    set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(shader_header "#pragma once\n#include <string_view>\nnamespace ff::transport_shaders {\n")
    foreach(shader IN ITEMS transport)
        set(shader_path "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.wgsl")
        file(READ "${shader_path}" shader_source)
        string(APPEND shader_header "inline constexpr std::string_view ${shader}_wgsl = R\"WGSL(${shader_source})WGSL\";\n")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_path}")
    endforeach()
    string(APPEND shader_header "}\n")
    file(MAKE_DIRECTORY "${generated_dir}")
    file(CONFIGURE OUTPUT "${generated_dir}/ff_transport_shaders.hpp" CONTENT "${shader_header}" @ONLY)

    add_library(ff_transport_gpu STATIC
        src/transport/transport_gpu.cpp
    )
    target_compile_features(ff_transport_gpu PUBLIC cxx_std_20)
    target_include_directories(ff_transport_gpu PRIVATE "${generated_dir}")
    target_link_libraries(ff_transport_gpu PUBLIC ff_transport ff_froxel_gpu ff_gpu)
    ff_transport_warnings(ff_transport_gpu)
endif()
