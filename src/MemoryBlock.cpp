#include "MemoryBlock.h"

using namespace std;

/*----------
MEMORYBLOCK
------------*/

MemoryBlock::MemoryBlock(size_t s) : size(s), refCount(0) {
    this->data = new int[size]();// the () is for 0 initialization
}

MemoryBlock::MemoryBlock(const MemoryBlock& other) : size(other.size), refCount(0){
    this->data = new int[size]();
    for (size_t i = 0; i < size; i++)
    {
        this->data[i] = other.data[i];
    }
}

MemoryBlock::~MemoryBlock() {
    delete[] this->data;
}

void MemoryBlock::writeToBlock(size_t offset, int value) {
    this->data[offset] = value;
}

int MemoryBlock::readFromBlock(size_t offset) const {
    return this->data[offset];
}

void MemoryBlock::acquire() {
    this->refCount++;
}

IdleAction MemoryBlock::release() {
    this->refCount--;
    if(refCount == 0) {
        return this->onLastRelease();
    }
}

/*----------
    KVBLOCK
------------*/

KVBlock::KVBlock(size_t size) : MemoryBlock(size) {}

KVBlock::KVBlock(const KVBlock& other) : MemoryBlock(other) {}

MemoryBlock* KVBlock::clone() const {
    MemoryBlock* clone = new KVBlock(*this);
    return clone;
}

IdleAction KVBlock::onLastRelease() const {
    return IdleAction::KeepCached;
}

/*----------
EmbeddingWorkspace
------------*/

EmbeddingWorkspace::EmbeddingWorkspace(size_t size) : MemoryBlock(size) {}

EmbeddingWorkspace::EmbeddingWorkspace(const EmbeddingWorkspace& other) : MemoryBlock(other) {}

MemoryBlock* EmbeddingWorkspace::clone() const {
    return new EmbeddingWorkspace(*this);
}

IdleAction EmbeddingWorkspace::onLastRelease() const {
    return IdleAction::Destroy;
}