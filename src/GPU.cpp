#include <string>
#include <cstddef>
#include <vector>

#include "GPU.h"
#include "Request.h"

using namespace std;

GPU::GPU(std::size_t BN, std::size_t BS) : blocksNum(BN), blockSize(BS) {}

std::size_t GPU::availableSlots() const {
    return 1; //TODO: Implement
}

std::size_t GPU::getBlocksForMemory(std::size_t memory) const {
    return 1; //TODO: Implement
}

void GPU::reserve(std::size_t n, const Request& request) {
    //TODO: Implement
}

void GPU::unreserve(std::size_t n, const Request& request) {
    //TODO: Implement
}

std::size_t GPU::allocateBlock(const Request& request) {
    return 1; //TODO: Implement
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot) {
    //TODO: Implement
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot) {
    //TODO: Implement
}

void GPU::acquire(std::size_t slot) {
    //TODO: Implement
}

void GPU::release(std::size_t) {
    //TODO: Implement
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks) {
    //TODO: Implement
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    //TODO: Implement
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const {
    return 1; //TODO: Implement
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value) {
    //TODO: Implement
}

PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
    const std::vector<std::string>& promptTokens) const {
        //TODO: Implement
    }