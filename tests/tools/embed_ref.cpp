// Reference tool: prints the expected output "[v1, v2, ...]" of an embedding request.
// It copies the hashing of Model::generateTokenEmbedding (supplied by the course),
// but writes into a plain array instead of a GPU, so it does not depend on our code.
//
// Build: g++ -std=c++11 -Wall -o tests/tools/embed_ref tests/tools/embed_ref.cpp
// Use:   tests/tools/embed_ref <modelId> <embeddingSize> <token1> <token2> ...
//        (pass the tokens AFTER tokenizing: no punctuation)
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static std::uint64_t mixByte(std::uint64_t state, unsigned char byte) {
    state ^= byte;
    state *= 1099511628211ULL;
    return state;
}

static std::uint64_t mixString(std::uint64_t state, const std::string& text) {
    const std::uint64_t length = static_cast<std::uint64_t>(text.size());
    for (unsigned int shift = 0; shift < 64; shift += 8)
        state = mixByte(state, static_cast<unsigned char>((length >> shift) & 0xFFULL));
    for (unsigned char byte : text)
        state = mixByte(state, byte);
    return state;
}

// Same math as Model::generateTokenEmbedding for ONE token.
static std::vector<int> embed(const std::string& modelId, std::size_t e, const std::string& token) {
    std::uint64_t state = 14695981039346656037ULL;
    state = mixString(state, modelId);
    state = mixString(state, token);
    std::vector<int> v;
    for (std::size_t i = 0; i < e; ++i) {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t value = state;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        value ^= value >> 31;
        v.push_back(static_cast<int>(value % 2001ULL) - 1000);
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <modelId> <embeddingSize> <tokens...>\n";
        return 1;
    }
    std::string modelId = argv[1];
    std::size_t e = std::strtoul(argv[2], nullptr, 10);
    std::vector<int> sum(e, 0);
    int n = argc - 3;
    for (int t = 3; t < argc; ++t) {
        std::vector<int> v = embed(modelId, e, argv[t]);
        for (std::size_t i = 0; i < e; ++i) sum[i] += v[i];
    }
    std::cout << "[";
    for (std::size_t i = 0; i < e; ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << sum[i] / n; // C++ integer division (rounds toward 0)
    }
    std::cout << "]\n";
    return 0;
}
