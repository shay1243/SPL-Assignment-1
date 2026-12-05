/*
 * MemoryBlock.h - the content of ONE GPU slot (spec 4.4.4).
 *
 * A block is a fixed-size array of ints (blockSize ints) on the heap.
 * Who owns what:
 *   - The GPU creates every block (with `new`) and is the only one that deletes it.
 *   - The block owns its `data` array -> it needs the Rule of 5.
 *   - Requests never hold a MemoryBlock*; they keep the slot index only.
 *
 * There are two concrete kinds of block:
 *   KVBlock            - used by GenerativeRequest; can be shared and cached (by prefix key).
 *   EmbeddingWorkspace - used by EmbeddingRequest; never shared, destroyed when released.
 */
#ifndef MEMORY_BLOCK_H_
#define MEMORY_BLOCK_H_

#include <string>

// What the GPU should do with a block when release() is called.
//   KeepCached - refCount reached 0: keep the block in its slot as an idle (cached) block.
//   Destroy    - refCount reached 0: delete the block and empty the slot.
//   Active     - (our addition) refCount is still > 0: someone still holds it, do nothing.
enum class IdleAction { KeepCached, Destroy, Active };

// Abstract base class: it has pure virtual functions (= 0), so you cannot create
// a plain MemoryBlock, only a KVBlock or an EmbeddingWorkspace.
class MemoryBlock{
protected:
    size_t size;     // number of ints in data (= the GPU's blockSize)
    int refCount;    // how many requests hold this block right now
    int* data;       // heap array of `size` ints, owned by this block (new[] / delete[])
public:
    // Allocates `size` ints, all 0. refCount starts at 0.
    MemoryBlock(size_t size);
    // copy constructor: deep copy, allocates its own array and copies the values. refCount of the copy is 0.
    MemoryBlock(const MemoryBlock& other);
    // move constructor: steals other's array; other is left with data == nullptr (safe to destroy).
    MemoryBlock(MemoryBlock&& other); // move constructor

    // peleg fixes: finishing rule of 5
    // Copy assignment: free our old array, then deep-copy other's array.
    MemoryBlock& operator=(const MemoryBlock& other);
    // Move assignment: free our old array, then steal other's array.
    MemoryBlock& operator=(MemoryBlock&& other) noexcept;

    // virtual: the GPU deletes blocks through a MemoryBlock*. Without `virtual`,
    // only ~MemoryBlock would run and the derived part would not be destroyed.
    virtual ~MemoryBlock(); // destructor


    // Called by "release" when refCount is 0. KVBlock - cached, EmbeddingWorkspace - destroyed
    virtual IdleAction onLastRelease() const = 0;
    // Returns a new heap copy of the SAME concrete type (KVBlock or EmbeddingWorkspace).
    // The caller (the GPU) owns the returned pointer and must delete it.
    virtual MemoryBlock* clone() const = 0;



    // Read / write one int at position `offset` (0 .. size-1). No bounds check.
    int readFromBlock(std::size_t offset) const;
    void writeToBlock(std::size_t offset, int value);
    // One more request holds this block.
    void acquire();
    // One request stops holding the block. Returns what the GPU should do now.
    IdleAction release();
    int getRefCount();
    // Idle = cached but nobody holds it -> the GPU may evict it.
    bool isIdle();
};

// A block of key/value vectors of a generative request.
// When released for the last time it stays cached (KeepCached), so a later request
// with the same prompt prefix can reuse it.
class KVBlock: public MemoryBlock{
public:
    // constructors
    KVBlock(size_t size);
    KVBlock(const KVBlock& other);
    KVBlock(KVBlock&& other);
    // assigns
    KVBlock& operator=(KVBlock&& other);
    KVBlock& operator=(const KVBlock& other);

    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock* clone() const;
};

// Scratch space of an embedding request (running sum + current token vector).
// Never shared, never cached: destroyed when released (Destroy).
class EmbeddingWorkspace: public MemoryBlock{
public:
    // constructors
    EmbeddingWorkspace(size_t size);
    EmbeddingWorkspace(const EmbeddingWorkspace& other);
    EmbeddingWorkspace(EmbeddingWorkspace&& other);
    // assigns
    EmbeddingWorkspace& operator=(EmbeddingWorkspace&& other);
    EmbeddingWorkspace& operator=(const EmbeddingWorkspace& other);

    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock* clone() const;
};

#endif