/*
 * MemoryBlock.cpp - implementation of MemoryBlock, KVBlock, EmbeddingWorkspace.
 * See include/MemoryBlock.h for what each function is for.
 */
#include "MemoryBlock.h"

using namespace std;

/*----------
MEMORYBLOCK
------------*/

// regular constructor
// `new int[s]()` - the () at the end fills the array with zeros.
MemoryBlock::MemoryBlock(size_t s) : size(s), refCount(0), data(new int[s]()){

}


// copy constructor
// (refCount is 0 and not copied because the copy is a NEW block: no request holds it yet.
//  The spec says so: a copy of a block has reference count 0.)
// Deep copy: the copy gets its OWN array, so the two blocks never share memory.
MemoryBlock::MemoryBlock(const MemoryBlock& other) : size(other.size), refCount(0), data(new int[other.size]()){

    for (size_t i = 0; i < size; i++)
    {
        this->data[i] = other.data[i];
    }
}

// move constructor
// Steal the pointer instead of copying the array (cheap).
// other.data = nullptr so other's destructor will not delete the array we now own.
MemoryBlock::MemoryBlock(MemoryBlock&& other) : size(other.size), refCount(other.refCount), data(other.data){
    other.data = nullptr;
}

// move assignment
MemoryBlock& MemoryBlock::operator=(MemoryBlock&& other){
    if (&other != this){            // self-move check: a = std::move(a) must not delete our own data
        this->size = other.size;
        // FIX: was 0, but the move constructor keeps refCount. A move transfers the whole block
        // (only a COPY starts at 0, spec 4.4.4), so both moves now keep it.
        this->refCount = other.refCount;
        delete [] this->data;       // free the array we owned before (else: memory leak)
        this->data = other.data;    // take other's array
        other.data = nullptr;       // other no longer owns it
    }
    return *this;                   // return a reference to ourselves (allows a = b = c)

}

// copy assignment
MemoryBlock& MemoryBlock::operator=(const MemoryBlock& other){
    if (&other != this){            // self-assignment check: a = a must not delete the data first
        this->size = other.size;
        this->refCount = 0; // refCount is copied because
        delete [] this->data;       // free our old array
        this->data = new int[size]();   // allocate a new one of the right size
        for (size_t i = 0; i < size; i++)   // and copy the values (deep copy)
        {
            this->data[i] = other.data[i];
        }

    }
    return *this;
}

// destructor
// data was allocated with new[], so it must be freed with delete[] (not delete).
// delete[] on nullptr does nothing, so a moved-from block is safe to destroy.
MemoryBlock::~MemoryBlock() {
    delete[] this->data;
}

// Read / write one int at position `offset` (0 .. size-1). No bounds check.
int MemoryBlock::readFromBlock(std::size_t offset) const {return this->data[offset];};

void MemoryBlock:: writeToBlock(std::size_t offset, int value) {this->data[offset] = value;};

// One more request holds this block.
void MemoryBlock::acquire() {this->refCount++;};

// memoryBlock release
// Returns Active while someone still holds the block.
// When the last holder releases it, asks the concrete class (virtual call):
// KVBlock -> KeepCached, EmbeddingWorkspace -> Destroy.
IdleAction MemoryBlock::release() {
    this->refCount--; // remove one "user" of the memoryBlock
    if(refCount <= 0) { // no one is using it now
        return this->onLastRelease();
    }
    else
        return IdleAction::Active; // still in use
}


// Idle = cached but nobody holds it -> the GPU may evict it.
bool MemoryBlock::isIdle() {return this->refCount==0;};

int MemoryBlock::getRefCount() {return this->refCount;};






/*----------
    KVBLOCK
------------*/
// The derived classes add no fields, so their constructors just call the base ones.

KVBlock::KVBlock(size_t size) : MemoryBlock(size) {}

KVBlock::KVBlock(const KVBlock& other) : MemoryBlock(other) {}

// std::move(other) turns `other` into an rvalue, so the base MOVE constructor is chosen.
KVBlock::KVBlock(KVBlock&& other) : MemoryBlock(std::move(other)) {}

KVBlock& KVBlock::operator=(KVBlock&& other){
    MemoryBlock::operator=(std::move(other));
    return *this;
}

KVBlock& KVBlock::operator=(const KVBlock& other){
    MemoryBlock::operator=(other);
    return *this;
}

// called when reCount is 0
IdleAction KVBlock::onLastRelease() const {return IdleAction::KeepCached;};

// clone: "virtual copy constructor". The GPU only has a MemoryBlock*, and clone()
// lets it copy the block without knowing the concrete type. The caller owns the result.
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

EmbeddingWorkspace& EmbeddingWorkspace::operator=(EmbeddingWorkspace&& other){
    MemoryBlock::operator=(std::move(other));
    return *this;
}

EmbeddingWorkspace& EmbeddingWorkspace::operator=(const EmbeddingWorkspace& other){
    MemoryBlock::operator=(other);
    return *this;
}


// called when reCount is 0
IdleAction EmbeddingWorkspace::onLastRelease() const {return IdleAction::Destroy;};

MemoryBlock* EmbeddingWorkspace::clone() const {
    return new EmbeddingWorkspace(*this);
}
