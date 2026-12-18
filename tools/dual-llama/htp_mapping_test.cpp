#include "../../src/llama-dual-placement.h"

#include <array>
#include <cstdio>
#include <vector>

int main() {
    // Captured 32B RPC early-weight placement, four HTP sessions.
    const std::array<int, 5> first_layers = {7, 18, 30, 42, 53};
    const std::array<std::vector<int>, 5> rpc = {{
        {0, 1, 2, 3}, {1, 2, 3, 0}, {2, 3, 0, 1, 2}, {3, 0, 1, 2}, {0, 1, 2, 3},
    }};
    const std::array<std::vector<int>, 5> legacy = {{
        {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 0, 1, 2, 3}, {1, 2, 3, 0}, {1, 2, 3, 0},
    }};
    for (bool rpc_mapping : {false, true}) {
        for (int sessions : {1, 2, 3, 4}) {
            int offset = 0;
            std::array<int, 4> counts{};
            for (int i = 0; i < int(rpc.size()); ++i) {
                const int n = int(rpc[i].size());
                const int rotate = llama_dual_phone_region_rotation(i, offset, sessions, rpc_mapping);
                for (int l = 0; l < n; ++l) {
                    const int actual = (rotate + int(llama_dual_layer_device_index(l, n, sessions, rpc_mapping))) % sessions;
                    const int expected = rpc_mapping ? (i + l) % sessions : (offset + l * sessions / n) % sessions;
                    if (actual != expected || (sessions == 4 && actual != (rpc_mapping ? rpc : legacy)[i][l])) {
                        std::fprintf(stderr, "FAIL mode=%s sessions=%d layer=%d actual=%d expected=%d\n",
                                     rpc_mapping ? "rpc" : "legacy", sessions, first_layers[i] + l, actual, expected);
                        return 1;
                    }
                    ++counts[actual];
                }
                offset = (offset + n) % sessions;
            }
            if (sessions == 4 && counts != (rpc_mapping ? std::array<int, 4>{5, 5, 6, 5} :
                                                         std::array<int, 4>{6, 5, 5, 5})) {
                return 1;
            }
            std::printf("PASS mode=%s sessions=%d layers=21\n", rpc_mapping ? "rpc" : "legacy", sessions);
        }
    }
}
