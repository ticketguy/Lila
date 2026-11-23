#include "native_bench.h"

#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "lila-bench-worker: read one JSON request from stdin; emit one JSON response.\n"
                  << "Operations: info, tokenize, trial. See engine/bench/README.md.\n";
        return 0;
    }
    if (argc != 1) {
        std::cerr << "Unexpected arguments; requests must be JSON on stdin.\n";
        return 2;
    }
    std::string request;
    char buffer[8192];
    while (std::cin.read(buffer, sizeof(buffer)) || std::cin.gcount() != 0) {
        request.append(buffer, static_cast<size_t>(std::cin.gcount()));
        if (request.size() > 16 * 1024 * 1024) {
            std::cerr << "Benchmark request exceeds 16 MiB.\n";
            return 2;
        }
    }
    if (request.empty()) {
        std::cerr << "No JSON request received on stdin.\n";
        return 2;
    }
    char error[2048] = {};
    char *response = nullptr;
    if (lila_bench_execute(request.c_str(), &response, error, sizeof(error)) != 0) {
        std::cerr << "Native benchmark failed: " << error << '\n';
        return 1;
    }
    std::cout << response << '\n';
    lila_bench_free_string(response);
    return std::cout.good() ? 0 : 1;
}
