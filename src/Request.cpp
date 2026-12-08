/*
 * Request.cpp - implementation of Request, GenerativeRequest, EmbeddingRequest.
 * See include/Request.h for the big picture.
 */
#include "Request.h"
#include "Model.h"
#include "GPU.h"
#include "Server.h"   // needed for server.Administer(...) in examine()

#include <algorithm> // for std::min in finished

using namespace std;

// `model` must be set in the initializer list: a reference must be bound when it is created.
Request::Request(int id, const Model& model, int admissionCycle, string prompt) : id(id), admissionCycle(admissionCycle), 
                    reservedBlocks(0), model(model) , tokens(), memoryBlocks() ,
                    cachedBlocksUsed(0) {
    this->tokens = model.tokenizer(prompt);
}

// Copy of `request` that refers to another model (the Server copy's model).
Request::Request(const Request& request, const Model& model) : id(request.id), admissionCycle(request.admissionCycle), 
                    reservedBlocks(request.reservedBlocks), model(model), 
                    tokens(request.tokens), memoryBlocks(request.memoryBlocks),
                    cachedBlocksUsed(request.cachedBlocksUsed){}

// Called once, when the request finishes: give back every block and the unused reservation.
void Request::deallocateMemory(GPU &gpu) {
    for (size_t i = 0; i < memoryBlocks.size(); i++)
        gpu.release(memoryBlocks[i]);
    gpu.unreserve(this->getNeedToUnreserve(), *this);
}

std::size_t Request::getNeedToUnreserve() const {
    return reservedBlocks - (memoryBlocks.size() - getCachedBlocksUsed());
}

std::size_t Request::getCachedBlocksUsed() const {
    return this->cachedBlocksUsed;
}

void Request::setCachedBlocksUsed(std::size_t n) {
    this->cachedBlocksUsed = n;
}

// FIX: getId and the Address constructor had their bodies in Request.h (spec: implementations go in .cpp).
int Request::getId() const {
    return this->id;
}

Address::Address(size_t s, size_t o) : slot(s), offset(o) {}

const Model& Request::getModel() const {
    return this->model;
}
int Request::getAdmissionCycle() const {
    return this->admissionCycle;
}

/* ------------------------
    Generative request
------------------------ */

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens) : Request(id, model, admissionCycle, prompt), 
        maxOutputTokens(maxOutputTokens), scriptedOutput(scriptedOutput), sentTokens(), isDecoding(false), outputTokens(), activeLocation(0,0),
        currentToken(0), blockFinished(true) { // FIX: these 2 fields moved here from Request (private now)
            outputTokens = model.tokenizer(scriptedOutput);
        }

GenerativeRequest::GenerativeRequest(const GenerativeRequest& request, const Model& model) : Request(request, model), 
        maxOutputTokens(request.maxOutputTokens), scriptedOutput(request.scriptedOutput), sentTokens(request.sentTokens), isDecoding(request.isDecoding), outputTokens(request.outputTokens), activeLocation(request.activeLocation),
        currentToken(request.currentToken), blockFinished(request.blockFinished) {} // FIX: fields moved from Request

// Double dispatch step 2: *this is a GenerativeRequest here, so the KVBlock overload is chosen.
void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
}

// (n + m - h) * embeddingSize, where h = prompt tokens already cached on this GPU.
std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const {
    PrefixMatch cache = this->findLongestPrefix(gpu);
    return (tokens.size() + maxOutputTokens - cache.matchedTokens) * model.getEmbeddingSize();
}

// On admission: take the cached prefix (acquire its blocks, skip its tokens),
// then reserve the blocks still needed for the rest of the sequence.
void GenerativeRequest::reserveMemory(GPU& gpu) {
    PrefixMatch cache = this->findLongestPrefix(gpu);
    setCachedBlocksUsed(cache.blockIds.size()); // added to calculate how many blocks to unreserve
    gpu.addCacheHits(cache.matchedTokens/(gpu.getBlockSize()/model.getEmbeddingSize()));

    for (size_t i = 0; i < cache.matchedTokens; i++)
        sentTokens.push_back(tokens[i]);
    currentToken = cache.matchedTokens;
    if(currentToken == tokens.size())
        isDecoding = true;
    for (size_t i = 0; i < cache.blockIds.size(); i++)
    {
        memoryBlocks.push_back(cache.blockIds[i]);
        gpu.acquire(cache.blockIds[i]);
    }
    size_t requiredMemory = (tokens.size() + maxOutputTokens - cache.matchedTokens) * model.getEmbeddingSize();
    requiredMemory = gpu.getBlocksForMemory(requiredMemory);
    gpu.reserve(requiredMemory, *this);
    reservedBlocks = requiredMemory;
}

// One token per call:
//   1. add the next token to sentTokens (the sequence so far)
//   2. write its KV vector at activeLocation (generateTokenEmbedding gets the WHOLE sequence,
//      so a token's vector depends on all the tokens before it)
//   3. move the offset; if the block is full: give it its prefix key and open a new block
//   4. when the prompt is done, switch to decoding: the next tokens come from outputTokens
void GenerativeRequest::act(GPU& gpu) {
    // Whole prompt was cached and the answer is empty: nothing to compute.
    // (Without this, outputTokens[0] is read from an empty vector.)
    if(this->finished())
        return;
    if(blockFinished) {
        memoryBlocks.push_back(gpu.allocateBlock(*this));
        activeLocation.slot = memoryBlocks[memoryBlocks.size() - 1];
        activeLocation.offset = 0;
        blockFinished = false;
    }

    //sends all tokens up until current
    if(!isDecoding)
        sentTokens.push_back(tokens[currentToken]);
    else
        sentTokens.push_back(outputTokens[currentToken - tokens.size()]);
    currentToken++;

    this->model.generateTokenEmbedding(this->sentTokens, gpu, activeLocation.slot, activeLocation.offset);
    this->activeLocation.offset += model.getEmbeddingSize();

    if(activeLocation.offset >= gpu.getBlockSize()) {
        gpu.assignPrefixToBlock(activeLocation.slot, sentTokens, model.getModelId());
        blockFinished = true;
    }

    if(!isDecoding && currentToken == tokens.size()) 
        isDecoding = true;

}

// The scripted output, cut after maxOutputTokens words.
string GenerativeRequest::getOutput() const {
    string output = "";
    for (size_t i = 0; i < min(outputTokens.size(), maxOutputTokens); i++) {
        if(i > 0)
            output += " ";
        output += outputTokens[i];
    }
    return output;
}

// new GenerativeRequest of the same type; the caller (Server) owns it.
Request* GenerativeRequest::clone(const Model& model) const {
    return new GenerativeRequest(*this, model);
}

bool GenerativeRequest::finished() const {
    // currentToken counts prompt tokens + output tokens (it is never reset).
    // An empty answer is covered too: act() sets isDecoding right after the last prompt token.
    return (isDecoding && (currentToken >= tokens.size() + min(maxOutputTokens, outputTokens.size())));
}

// Double dispatch with the Server: `this` is a GenerativeRequest*, so the right Administer runs.
bool GenerativeRequest::examine(Server& server) {
    return server.Administer(this);
}

// Cached prefix blocks that are idle on this GPU. Acquiring an idle block makes it active,
// so it costs a slot. A block another active request already holds costs nothing.
size_t GenerativeRequest::getNeededIdleBlocks(const GPU& gpu) const {
    size_t blockAmount = 0;
    PrefixMatch cache = this->findLongestPrefix(gpu);

    for (size_t i = 0; i < cache.blockIds.size(); i++)
    {
        if(!gpu.isBlockActive(cache.blockIds[i]))
            blockAmount++;
    }
    
    return blockAmount;
}

PrefixMatch GenerativeRequest::findLongestPrefix(const GPU& gpu) const {
    return gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
}

size_t GenerativeRequest::getMaxNeededMemory() const {
    return (tokens.size() + maxOutputTokens)*model.getEmbeddingSize();
}

vector<string> GenerativeRequest::getCacheableTokens() const {
    return this->tokens;
}

/* ------------------------
    Embedding request
------------------------ */

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt) : 
Request(id, model, admissionCycle, prompt), sumVector(model.getEmbeddingSize(), 0),
currentToken(0) {} // FIX: currentToken moved here from Request (private now)

EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest& request, const Model& model) : Request(request, model) , sumVector(request.sumVector),
    currentToken(request.currentToken) {} // FIX: currentToken moved here from Request

void EmbeddingRequest::allocateOneBlock(GPU& gpu, size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
}

// Workspace size = ceil(2 * embeddingSize / blockSize) blocks, whatever the prompt length.
void EmbeddingRequest::reserveMemory(GPU& gpu) {
    size_t neededBlocks = gpu.getBlocksForMemory(this->getMaxNeededMemory());
    gpu.reserve(neededBlocks, *this);
    reservedBlocks = neededBlocks;
    for (size_t i = 0; i < neededBlocks; i++)
        memoryBlocks.push_back(gpu.allocateBlock(*this));
}

// One prompt token per call: write its vector into the workspace, then read it back
// and store it in calculatedVectors (used by getOutput).
// An embedding request passes only the CURRENT token (not the whole prefix).
void EmbeddingRequest::act(GPU& gpu) {  
    
    vector<string> sentTokens;
    if (finished()){
        return; // protect from empty prompt
    }
    sentTokens.push_back(tokens[currentToken]);
    currentToken++;
    if(memoryBlocks.size() > 1) {   //either has two full blocks or one split
        //calculate new vector
        this->model.generateTokenEmbedding(sentTokens, gpu, memoryBlocks[1], 0);
        //save it to the running sum
        for (size_t i = 0; i < model.getEmbeddingSize(); i++)
            gpu.writeToBlock(memoryBlocks[0], i, (gpu.readFromBlock(memoryBlocks[0], i) + gpu.readFromBlock(memoryBlocks[1], i)));
    }
    else {
        //calculate new vector
        this->model.generateTokenEmbedding(sentTokens, gpu, memoryBlocks[0], model.getEmbeddingSize());
        //save it to the running sum
        for (size_t i = 0; i < model.getEmbeddingSize(); i++)
            gpu.writeToBlock(memoryBlocks[0], i, (gpu.readFromBlock(memoryBlocks[0], i) + gpu.readFromBlock(memoryBlocks[0], model.getEmbeddingSize() + i)));
    }
    //write to a local vector for output
    for (size_t i = 0; i < model.getEmbeddingSize(); i++)
        sumVector[i] = gpu.readFromBlock(memoryBlocks[0], i);
}

// The mean of the token vectors.
string EmbeddingRequest::getOutput() const {
    if (currentToken == 0){
        return "[]";
    }
    string output = "[";
    for (size_t i = 0; i < sumVector.size(); i++) {
        if(i > 0)
            output += ", ";
        output += to_string(sumVector[i]/static_cast<int>(currentToken));
    }
    output += "]";
    return output;
}

Request* EmbeddingRequest::clone(const Model& model) const {
    return new EmbeddingRequest(*this, model);
}

bool EmbeddingRequest::examine(Server& server) {
    return server.Administer(this);
}

PrefixMatch EmbeddingRequest::findLongestPrefix(const GPU& gpu) const {
    return PrefixMatch();
}

size_t EmbeddingRequest::getNeededMemory(const GPU& gpu) const {
    return this->getMaxNeededMemory();
}

size_t EmbeddingRequest::getMaxNeededMemory() const {
    return model.getEmbeddingSize() * 2;
}

vector<string> EmbeddingRequest::getCacheableTokens() const {
    return std::vector<std::string>();
}

bool EmbeddingRequest::finished() const {
    return this->currentToken >= tokens.size();
}