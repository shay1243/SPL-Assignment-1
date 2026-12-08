/*
 * GPU.cpp - implementation of the GPU (see include/GPU.h for the big picture).
 */
#include <string>
#include <cstddef>
#include <vector>

#include "GPU.h"
#include "Request.h"   // needed here: we call request.allocateOneBlock(...)

using namespace std;

// FIX: body moved here from GPU.h (spec: implementations go in .cpp).
PrefixMatch::PrefixMatch() : matchedTokens(0), blockIds() {}

// regular constructor
GPU::GPU(size_t blkNum, size_t blkSize) : blocksNum(blkNum), 
            blockSize(blkSize), reservedBlocks(0), activeBlocks(0), memory(blkNum, nullptr), blockCaches(blkNum),
            cacheHits(0), evictions(0){}

// copy constructor
// Deep copy: every block is cloned (clone() keeps the concrete type KVBlock/EmbeddingWorkspace).
// A cloned block starts with refCount 0, so we call acquire() refCount times to restore it.
// FIX: activeBlocks starts at 0 (acquire() counts it back up), but reservedBlocks is copied:
// nothing counts reservations back up, and a copy made mid-run must keep them (was 0 -> one slot too many).
GPU::GPU(const GPU& other) : blocksNum(other.blocksNum), blockSize(other.blockSize), 
                reservedBlocks(other.reservedBlocks), activeBlocks(0), memory(other.blocksNum, nullptr), blockCaches(other.blocksNum),
                cacheHits(other.cacheHits), evictions(other.evictions) {
                for (size_t i = 0; i < blocksNum; i++){
                    if(other.memory[i] != nullptr) {
                        memory[i] = other.memory[i]->clone();
                        blockCaches[i] = other.blockCaches[i];
                        for (int j = 0; j < other.memory[i]->getRefCount(); j++)
                            this->acquire(i);
                    }
                }
            }

// move constructor
// No copying of blocks: we take other's pointers and set other's slots to nullptr,
// so other's destructor will not delete the blocks we now own.
GPU::GPU(GPU&& other) : blocksNum(other.blocksNum), blockSize(other.blockSize), 
            reservedBlocks(other.reservedBlocks), activeBlocks(other.activeBlocks), memory(blocksNum, nullptr), blockCaches(blocksNum),
            cacheHits(other.cacheHits), evictions(other.evictions){
                for (size_t i = 0; i < blocksNum; i++){
                    if(other.memory[i] != nullptr) {
                        memory[i] = other.memory[i];
                        other.memory[i] = nullptr;
                        blockCaches[i] = other.blockCaches[i];
                        other.blockCaches[i] = PrefixCache();
                    }
                }
                other.activeBlocks = 0;
                other.reservedBlocks = 0;
                other.cacheHits = 0;
                other.evictions = 0;
            }

// destructor
// The GPU owns its blocks, so it deletes them. delete on nullptr does nothing.
// `delete` goes through MemoryBlock* -> the virtual destructor makes it safe.
GPU::~GPU() {
    for (size_t i = 0; i < memory.size(); i++)
        delete memory[i];
}

// copy assignemnt
// Same idea as the copy constructor, but first we must delete the blocks we held before.
GPU& GPU::operator=(const GPU& other) {
    if(this != &other) {
        for (size_t i = 0; i < memory.size(); i++){
            if(memory[i] != nullptr){
                delete memory[i];
                memory[i] = nullptr; // to prevent dangling reference
            }
        }
        this->blockSize = other.blockSize;
        this->blocksNum = other.blocksNum;
        this->reservedBlocks = other.reservedBlocks; // FIX: keep reservations (was 0), same as copy ctor
        this->activeBlocks = 0; // because incremented in acquire in the loop
        this->memory.resize(this->blocksNum);
        
        for (size_t i = 0; i < memory.size(); i++){
            if(other.memory[i] != nullptr) {
                this->memory[i] = other.memory[i]->clone();
                for (int j = 0; j < other.memory[i]->getRefCount(); j++)
                    this->acquire(i); // also increments this->activeBlocks
            }
        }
        this->blockCaches = other.blockCaches;
        this->cacheHits = other.cacheHits;
        this->evictions = other.evictions;
    }
    return *this;
}

// move assignment: delete our blocks, then take other's pointers.
GPU& GPU::operator=(GPU&& other) {
    if(this != &other) {
        for (size_t i = 0; i < memory.size(); i++){
            if(memory[i] != nullptr)
                delete memory[i];
        }
        this->blockSize = other.blockSize;
        this->blocksNum = other.blocksNum;
        this->reservedBlocks = other.reservedBlocks;
        this->activeBlocks = other.activeBlocks;
        this->memory.resize(this->blocksNum);
        this->blockCaches.resize(this->blocksNum);
        for (size_t i = 0; i < memory.size(); i++){
            this->memory[i] = other.memory[i];
            other.memory[i] = nullptr;
            blockCaches[i] = other.blockCaches[i];
            other.blockCaches[i] = PrefixCache();
        }
        this->cacheHits = other.cacheHits;
        this->evictions = other.evictions;
        other.activeBlocks = 0;
        other.reservedBlocks = 0;
        other.cacheHits = 0;
        other.evictions = 0;
    }
    return *this;
}

size_t GPU::availableSlots() const {
    return (this->blocksNum - this->reservedBlocks - this->activeBlocks);
}

// Integer division rounding UP: (a + b - 1) / b. Example: 5 ints, blocks of 4 -> 2 blocks.
size_t GPU::getBlocksForMemory(size_t memory) const {
    return (memory + blockSize - 1) / blockSize;
}

void GPU::reserve(size_t n, const Request& request) {
    this->reservedBlocks += n;
}

void GPU::unreserve(size_t n, const Request& request) {
    this->reservedBlocks -= n;
}

// Find a slot, then let the request create the right kind of block in it (double dispatch).
size_t GPU::allocateBlock(const Request& request) {
    size_t slot = findAvilableBlock(request);
    //need to think about what happens when request doesnt reserve enough memory
    request.allocateOneBlock(*this, slot);
    // FIX: the new block uses up one reservation. acquire() already counted it in activeBlocks,
    // so without this line it was counted twice (reserved + active). Not in acquire(): it is
    // also called for cache hits and copies, which never reserved.
    this->reservedBlocks--;
    return slot;
}

// 1) lowest empty slot (nullptr). 2) if none: lowest idle block -> delete it (evict),
//    empty the slot and forget its prefix key.
size_t GPU::findAvilableBlock(const Request& request) {
    //TODO:refactor
    size_t slot(0);
    size_t firstIdle(0);
    bool found(false);
    bool foundIdle(false);
    for (size_t i = 0; i < memory.size() && !found; i++)
    {
        if(memory[i] == nullptr) {
            slot = i;
            found = true;
        }
        else if(memory[i]->isIdle() && !foundIdle) {
            firstIdle = i;
            foundIdle = true;
        }
    }
    if (!found && foundIdle){
        slot = firstIdle;
        delete memory[slot];
        memory[slot] = nullptr;
        this->evictions++;
        blockCaches[slot] = PrefixCache();
    } else if(!found && !foundIdle){
        return this->blocksNum+1; // didnt find any idle or empty slot
    }
    return slot;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, size_t slot) {
    this->memory[slot] = new KVBlock(this->blockSize); //assumes block was freed before
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, size_t slot) {
    this->memory[slot] = new EmbeddingWorkspace(this->blockSize); //assumes block was freed before
}

// A block becomes active when its refCount goes from 0 to 1 -> count it in activeBlocks.
void GPU::acquire(size_t slot) {
    if(memory[slot]->getRefCount() == 0)
        this->activeBlocks++;
    (*(this->memory[slot])).acquire();
}

// Ask the block what to do (it answers by its concrete type, see MemoryBlock::release):
//   Active     -> still held by someone, nothing to do.
//   Destroy    -> EmbeddingWorkspace: delete it, empty the slot.
//   KeepCached -> KVBlock: keep it as idle cached block, but only if it has a prefix key;
//                 a block without a key can never be reused, so it is deleted too.
void GPU::release(size_t slot) {
    IdleAction action = (*(this->memory[slot])).release();
    if(action != IdleAction::Active) {
        if(action == IdleAction::Destroy) {
            delete this->memory[slot];
            this->memory[slot] = nullptr; //make sure there is no bad referance left
            this->blockCaches[slot] = PrefixCache();
        }
        else {
            if(this->blockCaches[slot].prefixKey == "") {
                //delete if not cached
                delete this->memory[slot];
                memory[slot] = nullptr;
                this->blockCaches[slot] = PrefixCache();
            }
        }
        activeBlocks--;
    }
}

// Copies the blocks of a cached prefix from another GPU (cross-GPU cache hit).
// Pass 1: for each block: if we already have its key -> skip it, but acquire (pin) our block so it wont be deleted on the second pass;
//         else copy it into the lowest empty slot and pin it; if no empty slot -> leftBlocks.
// Pass 2: copy leftBlocks over the lowest idle blocks (evictions). Pinned blocks are not idle.
// At the end, release the pinned slots -> they become idle cached blocks again.
void GPU::copyMemoryFromOtherGPU(const GPU& other, const vector<std::size_t>& blocks) {
    if(this != &other) {
        size_t foundIndex;
        bool foundEmpty;
        bool foundIdle;
        bool exists;
        vector<size_t> existingIndexes;
        // FIX: a block of the chain that this GPU already has was pinned only when its own turn came,
        // so copying an EARLIER block could evict it as "the lowest idle block" and then copy it back
        // (an extra eviction). Now we pin all of them first. The loop below pins them once more and
        // the final release loop releases both pins, so the reference counts stay correct.
        for (size_t j = 0; j < memory.size(); j++)
            for (size_t i = 0; i < blocks.size(); i++)
                if(memory[j] != nullptr && blockCaches[j].modelId == other.blockCaches[blocks[i]].modelId
                    && blockCaches[j].prefixKey == other.blockCaches[blocks[i]].prefixKey) {
                    this->acquire(j);
                    existingIndexes.push_back(j);
                }
        for (size_t i = 0; i < blocks.size(); i++){
            //reset indicators for new block
            foundIndex = 0;
            foundEmpty = false;
            foundIdle = false;
            exists = false;

            for (size_t j = 0; j < memory.size() && !exists; j++){
                if(memory[j] == nullptr && !foundEmpty) {
                    foundIndex = j;
                    foundEmpty = true;
                }
                else if(memory[j] != nullptr) {
                    if(this->blockCaches[j].modelId == other.blockCaches[blocks[i]].modelId 
                        && this->blockCaches[j].prefixKey == other.blockCaches[blocks[i]].prefixKey) {
                            exists = true;
                            existingIndexes.push_back(j);
                            this->acquire(j);   //to not override the blocks
                        }
                    else if(memory[j]->isIdle() && !foundEmpty &&!foundIdle) {
                        foundIndex = j;
                        foundIdle = true;
                    }
                }
            }

            if(!exists) {
                if(!foundEmpty && foundIdle) {  //reset the block before override
                    delete memory[foundIndex];
                    evictions++;
                } 

                memory[foundIndex] = other.memory[blocks[i]]->clone();
                blockCaches[foundIndex].modelId = other.blockCaches[blocks[i]].modelId;
                blockCaches[foundIndex].prefixKey = other.blockCaches[blocks[i]].prefixKey;
                blockCaches[foundIndex].blockId = foundIndex;
                this->acquire(foundIndex);  //to prevent override
                existingIndexes.push_back(foundIndex);
            }   
        }
        for (size_t i = 0; i < existingIndexes.size(); i++) //releases all false acquires
            this->release(existingIndexes[i]);
    }
}

// Builds the key string from the tokens, then checks that no other slot already has
// this model + key (two requests computed the same prefix at the same time).
void GPU::assignPrefixToBlock(size_t block, const vector<string>& prefixTokens, const string& modelId) {
    string key("");
    for (size_t i = 0; i < prefixTokens.size(); i++){
        key += prefixTokens[i] + ' ';
    }
    bool alreadyCached = false;
    for (size_t i = 0; i < blockCaches.size() && !alreadyCached; i++)
        if(blockCaches[i].modelId == modelId && blockCaches[i].prefixKey == key)
            alreadyCached = true;
    if(!alreadyCached) {
        this->blockCaches[block].modelId = modelId;
        this->blockCaches[block].prefixKey = key;
        this->blockCaches[block].blockId = block;
    }
}

int GPU::readFromBlock(size_t blockId, size_t offset) const {
    return this->memory[blockId]->readFromBlock(offset);
}

void GPU::writeToBlock(size_t blockId, size_t offset, int value) {
    this->memory[blockId]->writeToBlock(offset, value);
}

size_t GPU::getBlockSize() const{
    return this->blockSize;
}

size_t GPU::getBlockNum() const{
    return this->blocksNum;
}

// t = blockSize / embeddingSize tokens per block.
// Block k of the chain must have the key = the first (k+1)*t prompt tokens.
// We look for block 0, then block 1, ... and stop at the first one that is missing.
PrefixMatch GPU::findLongestCachedPrefix(const string& modelId, size_t embeddingSize,
    const vector<string>& promptTokens) const { //Rewrite later
        vector<PrefixCache> matchingCaches;
        size_t tokensPerBlock = blockSize/embeddingSize;
        string currentPrefix = "";
        size_t blockNum = 0;
        PrefixMatch bestMatch;
        bool matchFound = true;
        for (size_t i = 0; i < blockCaches.size(); i++){
            if(blockCaches[i].modelId == modelId)
                matchingCaches.push_back(blockCaches[i]);
        }

        while(matchingCaches.size() > 0 && (blockNum+1)*tokensPerBlock <= promptTokens.size() && matchFound) {
            matchFound = false;
            for (size_t i = 0; i < tokensPerBlock; i++){
                currentPrefix += promptTokens[i + blockNum * tokensPerBlock] + ' ';
            }
            for (size_t i = 0; i < matchingCaches.size(); i++){
                if(matchingCaches[i].prefixKey.find(currentPrefix) == string::npos) {
                    matchingCaches.erase(matchingCaches.begin() + i);
                    i--;
                }
                else if(matchingCaches[i].prefixKey == currentPrefix && !matchFound) {
                    bestMatch.blockIds.push_back(matchingCaches[i].blockId);
                    matchFound = true;
                }
            }  
            blockNum++;
        }
        bestMatch.matchedTokens = bestMatch.blockIds.size() * tokensPerBlock;
        return bestMatch;
    }





bool GPU::isBlockActive(size_t slot) const {
    return (memory[slot] != nullptr && memory[slot]->getRefCount() > 0);
};
    

std::size_t GPU::getCacheHits() const{
    return this->cacheHits;
}


std::size_t GPU::getEvictions() const{
    return this->evictions;
}

void GPU::addCacheHits(size_t hits){
    this->cacheHits += hits;
}