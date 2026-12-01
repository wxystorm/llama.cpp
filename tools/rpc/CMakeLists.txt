set(TARGET ggml-rpc-server)
add_executable(${TARGET} rpc-server.cpp)
target_include_directories(${TARGET} PRIVATE ../../src)
target_link_libraries(${TARGET} PRIVATE llama ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# Explicitly built diagnostic only; no change to default RPC server targets.
add_executable(htp-ffn-down-bench EXCLUDE_FROM_ALL htp-ffn-down-bench.cpp)
target_link_libraries(htp-ffn-down-bench PRIVATE ggml)
target_compile_features(htp-ffn-down-bench PRIVATE cxx_std_17)
