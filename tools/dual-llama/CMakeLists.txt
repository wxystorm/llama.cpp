add_executable(llama-dual dual.cpp)
target_link_libraries(llama-dual PRIVATE llama Threads::Threads)
target_compile_features(llama-dual PRIVATE cxx_std_17)
if (WIN32)
    target_link_libraries(llama-dual PRIVATE ws2_32)
endif()

add_executable(llama-dual-layout-plan layout-plan.cpp)
target_compile_features(llama-dual-layout-plan PRIVATE cxx_std_17)
target_link_libraries(llama-dual-layout-plan PRIVATE Threads::Threads)

# Opt-in CPU-only experiment; do not change the default build or online Planner.
add_executable(llama-dual-chunk-oracle EXCLUDE_FROM_ALL chunk-oracle.cpp)
target_compile_features(llama-dual-chunk-oracle PRIVATE cxx_std_17)
target_link_libraries(llama-dual-chunk-oracle PRIVATE Threads::Threads)
