// Standalone intermediate Region with the runtime's host hidden-state
// boundary and context sizing, without link or Bank work.
static int device_chunk_bench(int argc, char ** argv) {
    const bool htp = !strcmp(argv[1], "htp-chunk-bench");
    require(argc >= (htp ? 11 : 10),
            "gpu-chunk-bench MODEL BEGIN LAYERS THREADS WARMUP REPEATS KV[,KV...] WIDTH...; "
            "htp-chunk-bench MODEL BEGIN LAYERS THREADS WARMUP REPEATS SESSIONS KV[,KV...] WIDTH...");
    const int begin = number(argv[3], 1, 1023);
    const int depth = number(argv[4], 1, 1024 - begin);
    const int end = begin + depth;
    const int threads = number(argv[5], 1, 256);
    const int warmup = number(argv[6], 1, 100);
    const int repeats = number(argv[7], 3, 1000);
    const int sessions = htp ? number(argv[8], 1, 16) : 0;
    const int prefix_arg = htp ? 9 : 8;
    std::vector<int> prefixes, widths;
    std::istringstream values(argv[prefix_arg]);
    std::string value;
    while (std::getline(values, value, ',')) {
        prefixes.push_back(number(value.c_str(), 0, capacity-1));
    }
    require(!prefixes.empty(), "missing KV length");
    for (int i = prefix_arg + 1; i < argc; ++i) {
        widths.push_back(number(argv[i], 1, capacity));
    }
    const int max_prefix = *std::max_element(prefixes.begin(), prefixes.end());
    const int max_width = *std::max_element(widths.begin(), widths.end());
    require(max_prefix + max_width <= capacity, "KV + width exceeds context capacity");

    const char * mapping = std::getenv("LLAMA_DUAL_HTP_MAPPING");
    require(!htp || !mapping || !strcmp(mapping, "legacy") || !strcmp(mapping, "rpc"),
            "HTP benchmark supports legacy or rpc mapping");
    const bool rpc = htp && mapping && !strcmp(mapping, "rpc");
    runner local(argv[2], end, threads, depth, std::min(sessions, depth), begin, 0,
                 nullptr, !htp, nullptr, true, rpc, sessions);
    require(end < llama_model_n_layer(local.model.get()), "select an interior region");
    std::mt19937 rng(42);
    std::vector<float> input(size_t(max_prefix + max_width) * local.dim);
    for (auto & v : input) {
        v = (int(rng() % 2001) - 1000) * 0.0001f;
    }
    fprintf(stderr, "CHUNK_BENCH backend=%s sessions=%d mapping=%s begin=%d end=%d dim=%d repeats=%d warmup=%d\n",
            htp ? "HTP" : "CUDA0", std::min(sessions, depth), rpc ? "rpc" : "legacy",
            begin, end, local.dim, repeats, warmup);
    std::shuffle(widths.begin(), widths.end(), rng);
    // Reverse the second pass to limit bias from gradual clock drift.
    for (int pass = 0; pass < 2; ++pass) {
        const int count = pass ? repeats - repeats/2 : repeats/2;
        for (int width : widths) {
            local.initialize(threads, depth, end, width);
            auto * ctx = local.ctx.get();
            require(int(llama_n_ubatch(ctx)) >= width, "chunk exceeds physical batch");
            auto * memory = llama_get_memory(ctx);
            require(memory != nullptr, "missing KV cache");
            for (int prefix : prefixes) {
                for (int rep = -warmup; rep < count; ++rep) {
                    llama_memory_clear(memory, true);
                    for (int pos = 0; pos < prefix; pos += width) {
                        local.run(pos, std::min(width, prefix-pos), nullptr,
                                  input.data() + size_t(pos)*local.dim, true);
                    }
                    llama_synchronize(ctx);
                    const auto start = ggml_time_us();
                    float * out = local.run(prefix, width, nullptr, input.data() + size_t(prefix)*local.dim, true);
                    llama_synchronize(ctx);
                    const auto us = ggml_time_us() - start;
                    require(us > 0, "invalid sample duration");
                    require(std::all_of(out, out + size_t(width)*local.dim,
                            [](float v) { return std::isfinite(v); }), "non-finite hidden state");
                    if (rep >= 0) {
                        printf("CHUNK_SAMPLE %d %d %d %lld\n", prefix, width,
                               rep + (pass ? repeats/2 : 0), (long long) us);
                    }
                }
                fflush(stdout);
            }
            local.ctx.reset();
        }
        std::reverse(widths.begin(), widths.end());
    }
    return 0;
}
