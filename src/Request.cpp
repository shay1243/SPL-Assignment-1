#include "Request.h"
#include "Model.h"
#include "GPU.h"

using namespace std;

Request::Request(int id, const Model& model, int admissionCycle, string prompt) : id(id), model(model),
                     admissionCycle(admissionCycle), currentToken(0) , activeLocation(0,0), reservedBlocks(0), memoryBlocks(), tokens() {
    this->tokens = model.tokenizer(prompt);
}

Request::Request(const Request& request, const Model& model) : id(request.id), model(model), 
                    admissionCycle(request.admissionCycle), currentToken(request.currentToken), 
                    activeLocation(request.activeLocation), tokens(request.tokens), reservedBlocks(0) {}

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
    maxOutputTokens(maxOutputTokens), scriptedOutput(scriptedOutput), cachedBlocks(0), sentTokens() {}

GenerativeRequest::GenerativeRequest(const GenerativeRequest& request, const Model& model) : Request(request, model), 
                                        maxOutputTokens(request.maxOutputTokens), scriptedOutput(request.scriptedOutput) , cachedBlocks(0), sentTokens(){}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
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
    if(activeLocation.offset >= gpu.getBlockSize() && !this->finished()) {
        //need to assign prefix to block
        memoryBlocks.push_back(gpu.allocateBlock(*this));
        activeLocation.slot = memoryBlocks[memoryBlocks.size() - 1];
        activeLocation.offset = 0;
    }
}

Request* GenerativeRequest::clone(const Model& model) const {
    return new GenerativeRequest(*this, model);
}

/* ------------------------
    Embedding request
------------------------ */

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt) : 
Request(id, model, admissionCycle, prompt) {}

EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest& request, const Model& model) : Request(request, model) {}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
    gpu.acquire(slot);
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

    this->activeLocation.offset += model.getEmbeddingSize();
    if(activeLocation.offset >= gpu.getBlockSize() && !this->finished()) {
        gpu.allocateBlock(*this);
        activeLocation.slot = memoryBlocks[memoryBlocks.size() - 1];
        activeLocation.offset = 0;
    }
}

string EmbeddingRequest::getOutput() const {
    //TODO: need to finish
    return "";
}

Request* EmbeddingRequest::clone(const Model& model) const {
    return new EmbeddingRequest(*this, model);
}