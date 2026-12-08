/*
 * Request.h - one job sent to the server (spec 4.4.5).
 *
 * Request is abstract. Two concrete kinds:
 *   GenerativeRequest - reads the prompt (prefill), then produces output tokens (decode).
 *                       Writes KV vectors into KVBlocks, which can be cached and shared.
 *   EmbeddingRequest  - computes the mean vector of its prompt tokens, in a workspace block.
 *
 * Lifecycle (the state is WHICH server vector holds the request, not a field):
 *   pending (nonSubmittedRequests) -> waiting -> active -> finished (deleted)
 *   or: rejected on arrival (deleted) if it can never fit in any GPU.
 *
 * Ownership:
 *   - The Server owns every Request (it news and deletes them through Request*).
 *   - A Request does NOT own its Model: it holds a `const Model&` (non-owning reference).
 *   - A Request does NOT own its blocks: it keeps only their slot numbers (memoryBlocks);
 *     the GPU owns the blocks.
 */
#ifndef REQUEST_H_
#define REQUEST_H_

#include <string>
#include <vector>

#include "Model.h"
#include "GPU.h"

class Server;   // forward declaration, for examine(Server&)

// Where the request writes its next token vector: block slot + offset inside the block.
struct Address {
    size_t slot;
    size_t offset;
    Address(size_t s, size_t o); // FIX: body moved to Request.cpp (spec: no implementations in .h)
};

class Request{

protected:
    int id;                  // "id" from the config file
    int admissionCycle;      // "cycle": the cycle in which the request arrives
    std::size_t reservedBlocks;  // how many blocks this request reserved on its GPU
    const Model& model;      // NOT owned. A reference can't be re-seated -> no default copy assignment
    std::vector<std::string> tokens;         // the prompt, split by model.tokenizer
    std::vector<std::size_t> memoryBlocks;   // slots of the blocks this request holds, in order
    // FIX: currentToken and blockFinished were ADDED protected fields here, but the spec allows only
    // private added fields. Only the subclasses use them, so they are now private fields there.

private:
    std::size_t cachedBlocksUsed;  // how many of memoryBlocks came from the cache (never reserved)

protected:
    // Subclasses can't touch the private field, so they use these.
    std::size_t getCachedBlocksUsed() const;
    void setCachedBlocksUsed(std::size_t n);

public:
    // Saves the fields and splits the prompt into tokens.
    Request(int id, const Model& model, int admissionCycle, std::string prompt);    //done
    // Our addition: copy of `request`, but pointing to another model (used by clone).
    Request(const Request& request, const Model& model);
    // virtual: the Server deletes requests through Request*, so the derived destructor must run.
    virtual ~Request() = default;
    // Ints the request still has to write on this GPU (takes the cached prefix into account).
    virtual std::size_t getNeededMemory(const GPU& gpu) const=0;    //done
    // Ints needed with no cache at all. Used for the rejection check and by ShortestJobPolicy.
    virtual std::size_t getMaxNeededMemory() const=0;   //done
    // Tokens that can be cached: the prompt for generative, nothing for embedding.
    virtual std::vector<std::string> getCacheableTokens() const=0;  //done
    // Double dispatch, called by GPU::allocateBlock. Inside the derived class `*this` has the
    // derived static type, so gpu.addMemoryBlock(*this, slot) picks the right overload.
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const = 0;    //done
    // "Virtual copy constructor": a new heap copy of the same concrete type, using `model`.
    // The caller owns the result. (Used when the Server is copied.)
    virtual Request* clone(const Model& model) const = 0;
    // On finish: unreserve the blocks not used, and release every block in memoryBlocks.
    void deallocateMemory(GPU& gpu);    //done
    // One unit of work = one token (see spec 4.1).
    virtual void act(GPU& gpu)=0;   //done
    // true iff the request has finished.
    virtual bool finished() const = 0;  //needs rework
    // Called on admission. Generative: acquire cached prefix blocks + reserve the rest.
    // Embedding: reserve and allocate its workspace.
    virtual void reserveMemory(GPU& gpu) = 0;
    // The text printed after "finished <id> cycle=<c> gpu=<g>: ".
    virtual std::string getOutput() const = 0;
    // Blocks reserved but not used (given back to the GPU on finish).
    virtual std::size_t getNeedToUnreserve() const;
    int getId() const; // FIX: body moved to Request.cpp (spec: no implementations in .h)
    const Model& getModel() const;
    int getAdmissionCycle() const;

    // Our addition (double dispatch with the Server): each subclass calls the matching
    // server.Administer(this) overload, so the Server knows the concrete type.
    virtual bool examine(Server& server) = 0;

    virtual PrefixMatch findLongestPrefix(const GPU& gpu) const = 0;
};

class GenerativeRequest: public Request{
private:
    //std::size_t cachedBlocks;
    std::size_t maxOutputTokens;     // upper bound on output tokens
    std::string scriptedOutput;      // the output the "model" will produce
    std::vector<std::string> sentTokens;   // all tokens processed so far (prompt, then output)
    bool isDecoding;                 // false = still reading the prompt, true = producing output
    std::vector<std::string> outputTokens; // scriptedOutput split into tokens (computed once)
    Address activeLocation;  // where the next vector is written
    std::size_t currentToken;    // index of the next token to process (FIX: moved here from Request, now private)
    bool blockFinished;          // the current block is full -> allocate a new one (FIX: moved here from Request, now private)

public:
    GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens);
    GenerativeRequest(const GenerativeRequest& request, const Model& model);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    // embeddingSize * (n - h + m): n prompt tokens, h cached prompt tokens on this GPU, m max output.
    virtual std::size_t getNeededMemory(const GPU& gpu) const;
    // embeddingSize * (n + m)
    virtual std::size_t getMaxNeededMemory() const;
    virtual void reserveMemory(GPU& gpu);
    virtual std::vector<std::string> getCacheableTokens() const;
    // The generated tokens joined by single spaces.
    virtual std::string getOutput() const;
    virtual void act(GPU& gpu);
    virtual Request* clone(const Model& model) const;
    virtual bool finished() const;

    virtual bool examine(Server& server);
    // Our additions: number of cached prefix blocks that are idle on this GPU
    // (acquiring them takes a slot), and the cached prefix itself.
    std::size_t getNeededIdleBlocks(const GPU& gpu) const;
    virtual PrefixMatch findLongestPrefix(const GPU& gpu) const;
};

class EmbeddingRequest: public Request{
public:
    EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt);
    EmbeddingRequest(const EmbeddingRequest& request, const Model& model);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    // An embedding request never uses the cache, so "needed" = "max needed".
    virtual std::size_t getNeededMemory(const GPU& gpu) const;
    // 2 * embeddingSize ints: the running sum + the current token's vector.
    virtual std::size_t getMaxNeededMemory() const;
    virtual void reserveMemory(GPU& gpu);
    // The mean vector, printed as "[v1, v2, ...]" (C++ integer division).
    virtual std::string getOutput() const;
    virtual std::vector<std::string> getCacheableTokens() const;
    virtual void act(GPU& gpu);
    virtual Request* clone(const Model& model) const;
    // Finished when every prompt token was added to the sum.
    virtual bool finished() const;

    virtual bool examine(Server& server);
    virtual PrefixMatch findLongestPrefix(const GPU& gpu) const;

private:
    std::vector<int> sumVector;
    std::size_t currentToken;    // index of the next prompt token (FIX: moved here from Request, now private)

};

#endif