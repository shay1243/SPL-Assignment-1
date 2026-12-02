#include "Request.h"
#include "Model.h"
#include "GPU.h"
#include "Server.h"

using namespace std;

Request::Request(int id, const Model& model, int admissionCycle, string prompt) : id(id), admissionCycle(admissionCycle), 
                    currentToken(0), reservedBlocks(0), model(model) , tokens(), memoryBlocks() , activeLocation(0,0) {
    this->tokens = model.tokenizer(prompt);
}

Request::Request(const Request& request, const Model& model) : id(request.id), admissionCycle(request.admissionCycle), 
                    currentToken(request.currentToken), reservedBlocks(0), model(model), 
                    tokens(request.tokens), memoryBlocks(), activeLocation(request.activeLocation){}

void Request::deallocateMemory(GPU &gpu) {
    for (size_t i = 0; i < memoryBlocks.size(); i++)
        gpu.release(memoryBlocks[i]);
    gpu.unreserve(this->getNeedToUnreserve(), *this);
}


/* ------------------------
    Generative request
------------------------ */

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens) : Request(id, model, admissionCycle, prompt), 
        cachedBlocks(0), maxOutputTokens(maxOutputTokens), scriptedOutput(scriptedOutput), sentTokens(), isDecoding(false) {}

GenerativeRequest::GenerativeRequest(const GenerativeRequest& request, const Model& model) : Request(request, model), 
        cachedBlocks(0),maxOutputTokens(request.maxOutputTokens), scriptedOutput(request.scriptedOutput), sentTokens(), isDecoding(false){}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
}

std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const {
    PrefixMatch cache = gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
    return (tokens.size() + maxOutputTokens - cache.matchedTokens) * model.getEmbeddingSize();
}

void GenerativeRequest::reserveMemory(GPU& gpu) {
    PrefixMatch cache = gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
    for (size_t i = 0; i < cache.matchedTokens; i++)
        sentTokens.push_back(tokens[i]);
    currentToken = cache.matchedTokens;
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

void GenerativeRequest::act(GPU& gpu) {
    //sends all tokens up until current
    sentTokens.push_back(tokens[currentToken]);
    currentToken++;

    if(memoryBlocks.size() == 0) {
        memoryBlocks.push_back(gpu.allocateBlock(*this));
        activeLocation.slot = memoryBlocks[0];
        activeLocation.offset = 0;
    }

    //need to find slot and offset
    this->model.generateTokenEmbedding(this->sentTokens, gpu, activeLocation.slot, activeLocation.offset);

    this->activeLocation.offset += model.getEmbeddingSize();
    if(activeLocation.offset >= gpu.getBlockSize()) {
        //need to assign prefix to block
        gpu.assignPrefixToBlock(activeLocation.slot, sentTokens, model.getModelId());
        if(!this->finished()) {
            memoryBlocks.push_back(gpu.allocateBlock(*this));
            activeLocation.slot = memoryBlocks[memoryBlocks.size() - 1];
            activeLocation.offset = 0; 
        }
    }
    if(!isDecoding && currentToken == tokens.size()) {
        tokens.clear();
        tokens = model.tokenizer(scriptedOutput);
        currentToken = 0;
        isDecoding = true;
    }
}

string GenerativeRequest::getOutput() const {
    size_t prevSpace = 0;
    if(maxOutputTokens < model.tokenizer(scriptedOutput).size()) {
        for (size_t i = 0; i <= maxOutputTokens; i++)
        {
            prevSpace = scriptedOutput.find(' ', prevSpace + 1);
        }
        return scriptedOutput.substr(0, prevSpace);
    }
    else
        return scriptedOutput;
}

Request* GenerativeRequest::clone(const Model& model) const {
    return new GenerativeRequest(*this, model);
}

bool GenerativeRequest::finished() const {
    return (isDecoding && currentToken == maxOutputTokens);
}

bool GenerativeRequest::examine(Server& server) {
    return server.Administer(this);
}

size_t GenerativeRequest::getNeededIdleBlocks(const GPU& gpu) const {
    size_t blockAmount = 0;
    PrefixMatch cache = gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);

    for (size_t i = 0; i < cache.blockIds.size(); i++)
    {
        if(!gpu.isBlockActive(cache.blockIds[i]))
            blockAmount++;
    }
    
    return blockAmount;
}

PrefixMatch GenerativeRequest::findLongestPrefix(GPU& gpu) {
    return gpu.findLongestCachedPrefix(model.getModelId(), model.getEmbeddingSize(), tokens);
}

/* ------------------------
    Embedding request
------------------------ */

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt) : 
Request(id, model, admissionCycle, prompt), calculatedVectors() {}

EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest& request, const Model& model) : Request(request, model), calculatedVectors() {}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
}

void EmbeddingRequest::reserveMemory(GPU& gpu) {
    size_t neededBlocks = gpu.getBlocksForMemory(this->getMaxNeededMemory());
    gpu.reserve(neededBlocks, *this);
    reservedBlocks = neededBlocks;
}

void EmbeddingRequest::act(GPU& gpu) {
    vector<string> sentTokens;
    sentTokens.push_back(tokens[currentToken]);
    currentToken++;

    if(memoryBlocks.size() == 0) {
        gpu.allocateBlock(*this);
        activeLocation.slot = memoryBlocks[0];
        activeLocation.offset = 0;
    }

    //need to find slot and offset
    this->model.generateTokenEmbedding(sentTokens, gpu, activeLocation.slot, activeLocation.offset);
    for (size_t i = 0; i < model.getEmbeddingSize(); i++)
    {
        calculatedVectors.push_back(gpu.readFromBlock(activeLocation.slot, activeLocation.offset + i));
    }
    

    this->activeLocation.offset += model.getEmbeddingSize();
    if(activeLocation.offset >= gpu.getBlockSize() && !this->finished()) {
        gpu.allocateBlock(*this);
        activeLocation.slot = memoryBlocks[memoryBlocks.size() - 1];
        activeLocation.offset = 0;
    }
}

string EmbeddingRequest::getOutput() const {
    long sum = 0;
    for (size_t i = 0; i < calculatedVectors.size(); i++)
    {
        sum += calculatedVectors[i];
    }
    
    return std::to_string(sum/calculatedVectors.size());
}

Request* EmbeddingRequest::clone(const Model& model) const {
    return new EmbeddingRequest(*this, model);
}

bool EmbeddingRequest::examine(Server& server) {
    return server.Administer(this);
}