/*
 * GPU.h - the simulated memory of one graphics card (spec 4.4.3).
 *
 * The GPU has `blocksNum` slots. Each slot holds a MemoryBlock* or nullptr (empty).
 * Every slot is in exactly one of 3 states:
 *   nullptr                     -> empty, can take a new block
 *   block with refCount > 0     -> active, someone uses it
 *   block with refCount == 0    -> idle (a cached KVBlock), can be EVICTED to make room
 *
 * Ownership: the GPU creates every block (new) and is the only one that deletes it.
 *   -> the GPU owns heap memory -> it needs the Rule of 5.
 * Requests refer to blocks only by slot index, never by pointer.
 *
 * Reservations: when a request is admitted it "reserves" the number of blocks it will
 * still create. availableSlots() = blocksNum - active blocks - reserved blocks.
 *
 * Prefix cache: for every slot the GPU remembers the model id and the "prefix key"
 * (all tokens from the start of the request up to the last token in that block).
 * findLongestCachedPrefix searches these keys so a new request can reuse blocks.
 */
#ifndef GPU_H_
#define GPU_H_

#include <string>
#include <cstddef>
#include <vector>

#include "MemoryBlock.h"

// Result of findLongestCachedPrefix.
struct PrefixMatch {
    std::size_t matchedTokens;              // how many prompt tokens the cached blocks cover
    std::vector<std::size_t> blockIds;      // the slots of those blocks, in order
    PrefixMatch() : matchedTokens(0), blockIds() {};
};

// What the GPU knows about the block in one slot (for prefix caching).
// An empty prefixKey means "this block has no key" -> it cannot be reused.
struct PrefixCache {
    std::string modelId = "";
    std::string prefixKey = "";
    std::size_t blockId = 0;      // the slot of the block
};

// Forward declarations: GPU.h only uses references to these classes.
// (Including Request.h here would create a circular include: Request.h includes GPU.h.)
class GenerativeRequest;
class EmbeddingRequest;
class Request;

class GPU{
public:

    // Creates a GPU with blocksNum empty slots (nullptr) and no reservations.
    GPU(std::size_t blocksNum, std::size_t blockSize);
    // ---- Rule of 5 (the GPU owns its blocks) ----
    // Copy: clones every block (deep copy) and restores the reference counts.
    GPU(const GPU& other);
    // Move: takes other's block pointers; other is left with nullptr slots.
    GPU(GPU&& other);
    // Deletes every block the GPU still holds.
    ~GPU();
    GPU& operator=(const GPU& other);
    GPU& operator=(GPU&& other);

    // blocksNum - #active blocks - #reserved blocks. Idle blocks count as available.
    std::size_t availableSlots() const;
    // How many blocks are needed for `memory` ints (rounded UP).
    std::size_t getBlocksForMemory(std::size_t memory) const;
    // Add / remove n blocks to the reservation of `request`.
    void reserve(std::size_t n, const Request& request);
    void unreserve(std::size_t n, const Request& request);
    // Creates one new block for `request` and returns its slot.
    // Slot choice: the lowest empty slot; if none, evict the lowest idle block.
    // Which kind of block (KV / workspace) is decided by double dispatch:
    //   allocateBlock -> request.allocateOneBlock(gpu, slot) -> gpu.addMemoryBlock(*this, slot)
    std::size_t allocateBlock(const Request& request);
    // Called back by allocateOneBlock. Overloads: the compiler picks one by the request's
    // STATIC type, which is known inside GenerativeRequest / EmbeddingRequest.
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);   // creates a KVBlock
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);    // creates an EmbeddingWorkspace
    // refCount + 1 of the block in `slot`.
    void acquire(std::size_t slot);
    // refCount - 1. At 0: keep it idle (KVBlock with a key) or delete it and empty the slot.
    void release(std::size_t slot);
    // Copies the cached KV blocks in slots `blocks` of `other` into this GPU, with their keys.
    // Used on admission when another GPU has a longer cached prefix.
    void copyMemoryFromOtherGPU(const GPU& other,const std::vector<std::size_t>& blocks);
    // Gives the block in slot `block` its prefix key (when the block becomes full).
    // If another block already has the same model + key, this block stays without a key.
    void assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    // Read / write one int of the block in slot blockId.
    int readFromBlock(std::size_t blockId, std::size_t offset) const;
    void writeToBlock(std::size_t blockId, std::size_t offset, int value);
    // Returns the slots of the cached blocks of `modelId` that cover the longest prefix
    // of promptTokens (first t tokens, then first 2t, ...; stops at the first missing block).
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;

    // ---- our additions ----
    std::size_t getBlockSize() const;
    std::size_t getBlockNum() const;
    // true if the slot holds a block that someone uses (refCount > 0).
    bool isBlockActive(size_t slot) const {return (memory[slot] != nullptr && memory[slot]->getRefCount() > 0);};
private:
    std::size_t blocksNum;        // number of slots
    std::size_t blockSize;        // ints per block (same for all GPUs)
    std::size_t reservedBlocks;   // total blocks promised to admitted requests, not created yet
    std::size_t activeBlocks;     // number of blocks with refCount > 0
    std::vector<MemoryBlock*> memory;      // the slots; nullptr = empty. OWNED by the GPU.
    std::vector<PrefixCache> blockCaches;  //caching implementation: model id + key of each slot

    // Finds the slot for a new block (empty first, else evicts the lowest idle block).
    std::size_t findAvilableBlock(const Request& request);
};

#endif