// 
// 
#include <string>
#include <cstddef>
#include <vector>

#include "GPU.h"
#include "Request.h"

using namespace std;

// regular constructor
GPU::GPU(size_t blkNum, size_t blkSize) : blocksNum(blkNum), 
            blockSize(blkSize), reservedBlocks(0), activeBlocks(0), memory(blkNum, nullptr), blockCaches(blkNum) {}

// copy onstructor
GPU::GPU(const GPU& other) : blocksNum(other.blocksNum), blockSize(other.blockSize), 
                reservedBlocks(0), activeBlocks(other.activeBlocks), memory(other.blocksNum, nullptr), blockCaches(other.blocksNum) {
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
GPU::GPU(GPU&& other) : blocksNum(other.blocksNum), blockSize(other.blockSize), 
            reservedBlocks(other.reservedBlocks), activeBlocks(other.activeBlocks), memory(blocksNum, nullptr), blockCaches(blocksNum){
                for (size_t i = 0; i < blocksNum; i++){
                    if(other.memory[i] != nullptr) {
                        memory[i] = other.memory[i];
                        other.memory[i] = nullptr;
                        blockCaches[i] = other.blockCaches[i];
                    }
                }
            }

// destructor
GPU::~GPU() {
    for (size_t i = 0; i < memory.size(); i++)
        delete memory[i];
}

// copy assignemnt
GPU& GPU::operator=(const GPU& other) {
    if(this != &other) {
        for (size_t i = 0; i < memory.size(); i++){
            if(memory[i] != nullptr)
                delete memory[i];
                memory[i] = nullptr; // to prevent dangling reference
        }
        this->blockSize = other.blockSize;
        this->blocksNum = other.blocksNum;
        this->reservedBlocks = 0; // TODO: check if to change to other.reservedBlocks
        this->activeBlocks = 0;
        this->memory.resize(this->blocksNum);
        for (size_t i = 0; i < memory.size(); i++){
            if(other.memory[i] != nullptr) {
                this->memory[i] = other.memory[i]->clone();
                for (int j = 0; j < other.memory[i]->getRefCount(); j++)
                    this->acquire(i);
            }
        }
        this->blockCaches = other.blockCaches;
    }
    return *this;
}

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
        for (size_t i = 0; i < memory.size(); i++){
            this->memory[i] = other.memory[i];
            other.memory[i] = nullptr;
        }
        this->blockCaches = other.blockCaches;
    }
    return *this;
}

size_t GPU::availableSlots() const {
    return (this->blocksNum - this->reservedBlocks - this->activeBlocks);
}

size_t GPU::getBlocksForMemory(size_t memory) const {
    return (memory + blockSize - 1) / blockSize;
}

void GPU::reserve(size_t n, const Request& request) {
    this->reservedBlocks += n;
}

void GPU::unreserve(size_t n, const Request& request) {
    this->reservedBlocks -= n;
}

size_t GPU::allocateBlock(const Request& request) {
    int slot = findAvilableBlock(request);
    //need to think about what happens when request doesnt reserve enough memory
    request.allocateOneBlock(*this, slot);
    return slot;
}

size_t GPU::findAvilableBlock(const Request& request) {
    //TODO:refactor
    size_t slot;
    bool found(false);
    for (size_t i = 0; i < memory.size() && !found; i++)
    {
        if(memory[i] == nullptr) {
            slot = i;
            found = true;
        }
    }
    if(!found) {
        //Evict first idle block
        for (size_t i = 0; i < memory.size() && !found; i++)
        {
            if(memory[i] != nullptr && memory[i]->isIdle()) {
                slot = i;
                found = true;
            }
        }
        delete memory[slot];
        memory[slot] = nullptr;
        blockCaches[slot] = PrefixCache();
    }
    return slot;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, size_t slot) {
    this->memory[slot] = new KVBlock(this->blockSize); //assumes block was freed before
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, size_t slot) {
    this->memory[slot] = new EmbeddingWorkspace(this->blockSize); //assumes block was freed before
}

void GPU::acquire(size_t slot) {
    if(memory[slot]->getRefCount() == 0)
        this->activeBlocks++;
    (*(this->memory[slot])).acquire();
}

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

void GPU::copyMemoryFromOtherGPU(const GPU& other, const vector<std::size_t>& blocks) {
    if(this != &other) {
        size_t counter = 0;
        vector<size_t> copiedSlots;
        for (size_t i = 0; i < memory.size() && counter < blocks.size(); i++){
            if(memory[i] == nullptr) {
                memory[i] = other.memory[blocks[counter]]->clone();
                blockCaches[i] = other.blockCaches[blocks[counter]];
                this->acquire(i);   //used to prevent overriding
                counter++;
                copiedSlots.push_back(i);
            }
        }
        if(counter < blocks.size()) {
            for (size_t i = 0; i < memory.size() && counter < blocks.size(); i++){
                if(memory[i] != nullptr && memory[i]->isIdle()) {
                    delete memory[i];
                    memory[i] = other.memory[blocks[counter]]->clone();
                    blockCaches[i] = other.blockCaches[blocks[counter]];
                    counter++;
                }
            }
        }
        for (size_t i = 0; i < copiedSlots.size(); i++)
            this->release(copiedSlots[i]);
    }
}

void GPU::assignPrefixToBlock(size_t block, const vector<string>& prefixTokens, const string& modelId) {
    string key("");
    for (size_t i = 0; i < prefixTokens.size(); i++){
        key += prefixTokens[i];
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

size_t GPU::getBlockSize() const{return this->blockSize;}
size_t GPU::getBlockNum() const{return this->blocksNum;}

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
                currentPrefix += promptTokens[i + blockNum * tokensPerBlock];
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