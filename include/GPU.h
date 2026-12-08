/**
 * @file GPU.h
 * @brief Declares GPU: the simulated memory of one graphics card (spec 4.4.3),
 *        plus the helper structs PrefixMatch and PrefixCache.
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
 *
 * Implementations are in src/GPU.cpp.
 */
#ifndef GPU_H_
#define GPU_H_

#include <string>
#include <cstddef>
#include <vector>

#include "MemoryBlock.h"

/**
 * @brief The result of findLongestCachedPrefix.
 */
struct PrefixMatch {
    std::size_t matchedTokens;              // how many prompt tokens the cached blocks cover
    std::vector<std::size_t> blockIds;      // the slots of those blocks, in order
    PrefixMatch(); // FIX: body moved to GPU.cpp (spec: no implementations in .h)
};

/**
 * @brief What the GPU knows about the block in one slot (for prefix caching).
 * @note An empty prefixKey means "this block has no key" -> it cannot be reused.
 */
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

    /**
     * @brief constructor. Creates a GPU with blocksNum empty slots (nullptr) and no reservations.
     * @param blocksNum - number of slots
     *      blockSize - number of ints in each block
     */
    GPU(std::size_t blocksNum, std::size_t blockSize);

    // ---- Rule of 5 (the GPU owns its blocks) ----

    /**
     * @brief copy constructor. Clones every block (deep copy) and restores the reference counts.
     * @param other - the GPU to copy
     */
    GPU(const GPU& other);

    /**
     * @brief move constructor. Takes other's block pointers.
     * @param other - the GPU to move from. It is left with nullptr slots.
     */
    GPU(GPU&& other);

    /**
     * @brief destructor. Deletes every block the GPU still holds.
     */
    ~GPU();

    /**
     * @brief copy assignment. Deletes this GPU's blocks, then deep-copies other's.
     * @param other - the GPU to copy
     * @return *this
     */
    GPU& operator=(const GPU& other);

    /**
     * @brief move assignment. Deletes this GPU's blocks, then takes other's block pointers.
     * @param other - the GPU to move from. It is left with nullptr slots.
     * @return *this
     */
    GPU& operator=(GPU&& other);

    /**
     * @brief How many slots a new request may still use.
     * @return blocksNum - #active blocks - #reserved blocks. Idle blocks count as available.
     */
    std::size_t availableSlots() const;

    /**
     * @brief How many blocks are needed to hold `memory` ints (rounded UP).
     * @param memory - number of ints
     * @return the number of blocks
     */
    std::size_t getBlocksForMemory(std::size_t memory) const;

    /**
     * @brief Adds n blocks to the reservation of `request`.
     * @param n - number of blocks
     * @param request - the request that reserves them
     */
    void reserve(std::size_t n, const Request& request);

    /**
     * @brief Removes n blocks from the reservation of `request`.
     * @param n - number of blocks
     * @param request - the request that reserved them
     */
    void unreserve(std::size_t n, const Request& request);

    /**
     * @brief Creates one new block for `request` and returns its slot.
     *        Slot choice: the lowest empty slot; if none, evict the lowest idle block.
     *        Which kind of block (KV / workspace) is decided by double dispatch:
     *        allocateBlock -> request.allocateOneBlock(gpu, slot) -> gpu.addMemoryBlock(*this, slot)
     * @param request - the request that needs the block
     * @return the slot of the new block
     */
    std::size_t allocateBlock(const Request& request);

    /**
     * @brief Creates a KVBlock in `slot`. Called back by GenerativeRequest::allocateOneBlock.
     * @param request - the generative request that owns the block
     * @param slot - where to put the block
     * @note Overload: the compiler picks it by the request's STATIC type.
     */
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);

    /**
     * @brief Creates an EmbeddingWorkspace in `slot`. Called back by EmbeddingRequest::allocateOneBlock.
     * @param request - the embedding request that owns the block
     * @param slot - where to put the block
     * @note Overload: the compiler picks it by the request's STATIC type.
     */
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);

    /**
     * @brief Adds 1 to the refCount of the block in `slot`.
     * @param slot - the block's slot
     */
    void acquire(std::size_t slot);

    /**
     * @brief Subtracts 1 from the refCount of the block in `slot`.
     *        At 0: keep it idle (KVBlock with a key) or delete it and empty the slot.
     * @param slot - the block's slot
     */
    void release(std::size_t slot);

    /**
     * @brief Copies the cached KV blocks in slots `blocks` of `other` into this GPU, with their keys.
     *        Used on admission when another GPU has a longer cached prefix.
     * @param other - the GPU to copy from
     * @param blocks - the slots (in other) of the blocks to copy
     */
    void copyMemoryFromOtherGPU(const GPU& other,const std::vector<std::size_t>& blocks);

    /**
     * @brief Gives the block in slot `block` its prefix key (when the block becomes full).
     *        If another block already has the same model + key, this block stays without a key.
     * @param block - the block's slot
     * @param prefixTokens - all tokens from the start of the request up to the block's last token
     * @param modelId - the model that made the block
     */
    void assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId);

    /**
     * @brief Reads one int from the block in slot blockId.
     * @param blockId - the block's slot
     * @param offset - the index inside the block
     * @return the int at that place
     */
    int readFromBlock(std::size_t blockId, std::size_t offset) const;

    /**
     * @brief Writes one int into the block in slot blockId.
     * @param blockId - the block's slot
     * @param offset - the index inside the block
     * @param value - the int to write
     */
    void writeToBlock(std::size_t blockId, std::size_t offset, int value);

    /**
     * @brief Finds the cached blocks of `modelId` that cover the longest prefix of promptTokens.
     *        Checks the first t tokens, then the first 2t, ...; stops at the first missing block.
     * @param modelId - the request's model
     * @param embeddingSize - the model's embedding size (used to compute t, tokens per block)
     * @param promptTokens - the request's prompt, as tokens
     * @return a PrefixMatch: how many tokens matched, and the slots of those blocks
     */
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;

    // ---- our additions ----

    /**
     * @brief getter for blockSize
     * @return this->blockSize
     */
    std::size_t getBlockSize() const;

    /**
     * @brief getter for blocksNum
     * @return this->blocksNum
     */
    std::size_t getBlockNum() const;

    /**
     * @brief Checks if the slot holds a block that someone uses.
     * @param slot - the slot to check
     * @return true if the slot is not empty and its block has refCount > 0
     */
    bool isBlockActive(size_t slot) const;
    

    std::size_t getCacheHits() const; 


    std::size_t getEvictions() const;

    void addCacheHits(size_t hits);

private:
    std::size_t blocksNum;        // number of slots
    std::size_t blockSize;        // ints per block (same for all GPUs)
    std::size_t reservedBlocks;   // total blocks promised to admitted requests, not created yet
    std::size_t activeBlocks;     // number of blocks with refCount > 0
    std::vector<MemoryBlock*> memory;      // the slots; nullptr = empty. OWNED by the GPU.
    std::vector<PrefixCache> blockCaches;  // caching implementation: model id + key of each slot
    std::size_t cacheHits;
    std::size_t evictions;

    /**
     * @brief Finds the slot for a new block (empty first, else evicts the lowest idle block).
     * @param request - the request that needs the block
     * @return the chosen slot
     */
    std::size_t findAvilableBlock(const Request& request);
};

#endif
