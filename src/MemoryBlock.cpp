#include "MemoryBlock.h"

using namespace std;

MemoryBlock::MemoryBlock(size_t s) : size(s), refCount(0) {
    this->data = new int[size]();// the () is for 0 initialization
}

MemoryBlock::MemoryBlock(MemoryBlock& other) : size(other.size), refCount(0){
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