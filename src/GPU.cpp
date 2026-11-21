#include <string>
#include <cstddef>
#include <vector>

#include "GPU.h"
#include "Request.h"
#include "MemoryBlock.h"

using namespace std;

GPU::GPU(size_t blkNum, size_t blkSize) : blocksNum(blkNum), 
            blockSize(blkSize), memory(blkNum, nullptr), reservedBlocks(0), activeBlocks(0), reservations() {}

size_t GPU::availableSlots() const {
    return (this->blocksNum - this->reservedBlocks - this->activeBlocks);
}

size_t GPU::getBlocksForMemory(size_t memory) const {
    return (this->blockSize + memory - 1) / memory;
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
            if(memory[i]->isIdle()) {
                slot = i;
                found = true;
            }
        }
        delete memory[slot];
        memory[slot] = nullptr;
        this->activeBlocks--;
    }
    return slot;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, size_t slot) {
    this->memory[slot] = new KVBlock(this->blockSize); //assumes block was freed before
    this->activeBlocks++;
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, size_t slot) {
    this->memory[slot] = new EmbeddingWorkspace(this->blockSize); //assumes block was freed before
    this->activeBlocks++;
}

void GPU::acquire(size_t slot) {
    (*(this->memory[slot])).acquire();
}

void GPU::release(size_t slot) {
    IdleAction action = (*(this->memory[slot])).release();
    if(action != IdleAction::Active) {
        if(action == IdleAction::Destroy) {
            delete this->memory[slot];
            this->memory[slot] = nullptr; //make sure there is no bad referance left
        }
    }
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const vector<std::size_t>& blocks) {
    if(this != &other) {
        size_t counter = 0;
        for (size_t i = 0; i < memory.size() && counter < blocks.size(); i++){
            if(memory[i] == nullptr) {
                memory[i] = other.memory[blocks[counter]]->clone();
                this->activeBlocks++;
                counter++;
            }
        }
        if(counter < blocks.size()) {
            for (size_t i = 0; i < memory.size() && counter < blocks.size(); i++){
                if(memory[i]->isIdle()) {
                    delete memory[i];
                    memory[i] = other.memory[blocks[counter]]->clone();
                    counter++;
                }
            }
        }
    }
}

void GPU::assignPrefixToBlock(size_t block, const vector<string>& prefixTokens, const string& modelId) {
    //TODO: Implement
}

int GPU::readFromBlock(size_t blockId, size_t offset) const {
    return this->memory[blockId]->readFromBlock(offset);
}

void GPU::writeToBlock(size_t blockId, size_t offset, int value) {
    this->memory[blockId]->writeToBlock(offset, value);
}

PrefixMatch GPU::findLongestCachedPrefix(const string& modelId, size_t embeddingSize,
    const vector<string>& promptTokens) const {
        //TODO: Implement
    }