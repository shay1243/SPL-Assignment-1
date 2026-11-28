#include "MemoryBlock.h"

using namespace std;

/*----------
MEMORYBLOCK
------------*/

// regular constructor
MemoryBlock::MemoryBlock(size_t s) : size(s), refCount(0) {
    this->data = new int[size]();// the () is for 0 initialization
}


// copy constructor
MemoryBlock::MemoryBlock(const MemoryBlock& other) : size(other.size), refCount(0){
    this->data = new int[size]();
    for (size_t i = 0; i < size; i++)
    {
        this->data[i] = other.data[i];
    }
}

// move constructor
MemoryBlock::MemoryBlock(MemoryBlock&& other) : size(other.size), refCount(other.refCount){
    this->data = other.data;
    other.data = nullptr;
}

// move assignment
MemoryBlock& MemoryBlock::operator=(MemoryBlock&& other) noexcept{
    if (&other != this){
        this->size = other.size;
        this->refCount = other.refCount;
        delete [] this->data;
        this->data = other.data;
        other.data = nullptr;
    }
    return *this;
    
}

// copy assignment
MemoryBlock& MemoryBlock::operator=(const MemoryBlock& other){
    if (&other != this){
        this->size = other.size;
        this->refCount = other.refCount;
        delete [] this->data;
        this->data = new int[size]();
        for (size_t i = 0; i < size; i++)
        {
            this->data[i] = other.data[i];
        }
        
    }
    return *this;
}


// destructor
MemoryBlock::~MemoryBlock() {
    delete[] this->data;
}

IdleAction MemoryBlock::release() {
    this->refCount--;
    if(refCount == 0) {
        return this->onLastRelease();
    }
    else
        return IdleAction::Active;
}

/*----------
    KVBLOCK
------------*/

KVBlock::KVBlock(size_t size) : MemoryBlock(size) {}

KVBlock::KVBlock(const KVBlock& other) : MemoryBlock(other) {}

KVBlock::KVBlock(KVBlock&& other) : MemoryBlock(std::move(other)) {}

KVBlock& KVBlock::operator=(const KVBlock& other) {
    if(this != &other) {
        delete[] this->data;
        this->size = other.size;
        this->refCount = 0;
        this->data = new int[this->size];
        for (size_t i = 0; i < this->size; i++)
        {
            this->data[i] = other.data[i];
        }   
    }
    return *this;
}

KVBlock& KVBlock::operator=(KVBlock&& other) {
    if(this != &other) {
        delete[] this->data;
        this->size = other.size;
        this->refCount = 0;
        this->data = other.data;
        other.data = nullptr;
    }
    return *this;
}

MemoryBlock* KVBlock::clone() const {
    MemoryBlock* clone = new KVBlock(*this);
    return clone;
}

/*----------
EmbeddingWorkspace
------------*/

EmbeddingWorkspace::EmbeddingWorkspace(size_t size) : MemoryBlock(size) {}

EmbeddingWorkspace::EmbeddingWorkspace(const EmbeddingWorkspace& other) : MemoryBlock(other) {}

EmbeddingWorkspace::EmbeddingWorkspace(EmbeddingWorkspace&& other) : MemoryBlock(std::move(other)) {};

EmbeddingWorkspace& EmbeddingWorkspace::operator=(const EmbeddingWorkspace& other) {
    if(this != &other) {
        delete[] this->data;
        this->size = other.size;
        this->refCount = 0;
        this->data = new int[this->size];
        for (size_t i = 0; i < this->size; i++)
        {
            this->data[i] = other.data[i];
        }   
    }
    return *this;
}

EmbeddingWorkspace& EmbeddingWorkspace::operator=(EmbeddingWorkspace&& other) {
    if(this != &other) {
        delete[] this->data;
        this->size = other.size;
        this->refCount = 0;
        this->data = other.data;
        other.data = nullptr;
    }
    return *this;
}

MemoryBlock* EmbeddingWorkspace::clone() const {
    return new EmbeddingWorkspace(*this);
}
