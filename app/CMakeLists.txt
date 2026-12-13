foreach(required IN ITEMS ff_world ff_detail_gpu ff_transport_gpu)
    if(NOT TARGET ${required})
        message(FATAL_ERROR "The app needs the ${required} target.")
    endif()
endforeach()

add_executable(froxel_app src/main.cpp)
target_compile_features(froxel_app PRIVATE cxx_std_20)
target_link_libraries(froxel_app PRIVATE ff_world ff_detail_gpu ff_transport_gpu)

if(MSVC)
    target_compile_options(froxel_app PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(froxel_app PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(COMMAND target_copy_webgpu_binaries)
    target_copy_webgpu_binaries(froxel_app)
endif()
