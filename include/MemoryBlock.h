#ifndef MEMORY_BLOCK_H_
#define MEMORY_BLOCK_H_

#include <string>

enum class IdleAction { KeepCached, Destroy, Active };

class MemoryBlock{
protected:
    size_t size;
    int refCount;
    int* data;
public:
    MemoryBlock(size_t size);
    MemoryBlock(const MemoryBlock& other); // copy constructor
    MemoryBlock(MemoryBlock&& other); // move constructor
        
    // peleg fixes: finishing rule of 5
    MemoryBlock& operator=(const MemoryBlock& other); // copy assignment
    MemoryBlock& operator=(MemoryBlock&& other) noexcept; // move assignment

    virtual ~MemoryBlock(); // destructor

    virtual IdleAction onLastRelease() const = 0;
    virtual MemoryBlock* clone() const = 0;



    int readFromBlock(std::size_t offset) const {return this->data[offset];};
    void writeToBlock(std::size_t offset, int value) {this->data[offset] = value;};
    void acquire() {this->refCount++;};
    IdleAction release();
    bool isIdle() {return this->refCount==0;};
};

class KVBlock: public MemoryBlock{
public:
    KVBlock(size_t size);
    KVBlock(const KVBlock& other);
    KVBlock(KVBlock&& other);
    KVBlock& operator=(const KVBlock& other);
    KVBlock& operator=(KVBlock&& other);
    virtual IdleAction onLastRelease() const {return IdleAction::KeepCached;};
    virtual MemoryBlock* clone() const;
};

class EmbeddingWorkspace: public MemoryBlock{
public:
    EmbeddingWorkspace(size_t size);
    EmbeddingWorkspace(const EmbeddingWorkspace& other);
    EmbeddingWorkspace(EmbeddingWorkspace&& other);
    EmbeddingWorkspace& operator=(const EmbeddingWorkspace& other);
    EmbeddingWorkspace& operator=(EmbeddingWorkspace&& other);
    virtual IdleAction onLastRelease() const {return IdleAction::Destroy;};
    virtual MemoryBlock* clone() const;
};

#endif