set(TARGET llama-gpu-projection-bench)
add_executable(${TARGET} EXCLUDE_FROM_ALL main.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
