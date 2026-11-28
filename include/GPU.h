#ifndef GPU_H_
#define GPU_H_

#include <string>
#include <cstddef>
#include <vector>

#include "MemoryBlock.h"

struct PrefixMatch {
    std::size_t matchedTokens;
    std::vector<std::size_t> blockIds;
    PrefixMatch() : matchedTokens(0), blockIds() {};
};

struct PrefixCache {
    std::string modelId = "";
    std::string prefixKey = "";
    std::size_t blockId = 0;
};

class GenerativeRequest;
class EmbeddingRequest;
class Request;

class GPU{
public:
    GPU(std::size_t blocksNum, std::size_t blockSize);
    GPU(const GPU& other);
    GPU(GPU&& other);
    ~GPU();
    GPU& operator=(const GPU& other);
    GPU& operator=(GPU&& other);
    std::size_t availableSlots() const;
    std::size_t getBlocksForMemory(std::size_t memory) const;
    void reserve(std::size_t n, const Request& request);
    void unreserve(std::size_t n, const Request& request);
    std::size_t allocateBlock(const Request& request);
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);
    void acquire(std::size_t slot);
    void release(std::size_t slot);
    void copyMemoryFromOtherGPU(const GPU& other,const std::vector<std::size_t>& blocks);
    void assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    int readFromBlock(std::size_t blockId, std::size_t offset) const;
    void writeToBlock(std::size_t blockId, std::size_t offset, int value);
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;

    std::size_t getBlockSize() {return this->blockSize;};
    std::size_t getBlockNum() {return this->blocksNum;};
    bool isBlockActive(size_t slot) const {return (memory[slot] != nullptr && memory[slot]->getRefCount() > 0);};
private:
    std::size_t blocksNum;
    std::size_t blockSize;
    std::size_t reservedBlocks;   
    std::size_t activeBlocks;
    std::vector<MemoryBlock*> memory;
    std::vector<PrefixCache> blockCaches;  //caching implementation

    std::size_t findAvilableBlock(const Request& request);
};

#endif