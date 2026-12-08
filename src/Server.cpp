/*
 * Server.cpp - implementation of the Server (see include/Server.h for the cycle).
 */
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <utility>   // std::move
#include "json.hpp"

#include "Server.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

// SUPPLIED BY THE COURSE - DO NOT CHANGE.
Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

// Builds everything from the config. Each GPU has memory_bytes / block_size slots.
// Every request gets a reference to the model with the same id.
Server::Server(std::string configPath) : gpus(), models(), nonSubmittedRequests(), waitingRequests(), activeRequests(), policy(nullptr), cycle(0) {
    Config config = readConfig(configPath);
    for (size_t i = 0; i < config.gpus.size(); i++)
    {
        gpus.push_back(GPU(config.gpus[i].memoryBytes/config.blockSize,config.blockSize));
    }
    for (size_t i = 0; i < config.models.size(); i++)
    {
        models.push_back(new Model(config.models[i].id, config.models[i].embeddingSize));
    }
    for (size_t i = 0; i < config.requests.size(); i++)
    {
        RequestConfig request = config.requests[i];
        Model* model;
        for (size_t i = 0; i < models.size(); i++)
        {
            if((*models[i]).getModelId() == request.modelId)
                model = models[i];
        }
        
        if(request.type == RequestType::Generative) {
            nonSubmittedRequests.push_back(new GenerativeRequest(request.id, *model ,request.admissionCycle, request.prompt, request.scriptedOutput, request.maxOutputTokens));
        }
        else {
            nonSubmittedRequests.push_back(new EmbeddingRequest(request.id, *model, request.admissionCycle, request.prompt));
        }
    }
    if(config.policy == "arrivalOrder")
        this->policy = new ArrivalOrderPolicy();
    else if(config.policy == "shortestJob")
        this->policy = new ShortestJobPolicy();
    else
        this->policy = new LongestPrefixPolicy();
}

// copy constructor (must be a DEEP copy, see spec 4.4.1)
Server::Server(const Server& other) : gpus(), models(), 
                nonSubmittedRequests(), waitingRequests(), 
                activeRequests(), policy(nullptr), cycle(other.cycle) {

    for (size_t i = 0; i < other.gpus.size(); i++){
        this->gpus.push_back(GPU(other.gpus[i]));
    }
        
    for (size_t i = 0; i < other.models.size(); i++){
        this->models.push_back(other.models[i]->clone());
    }

    for (size_t i = 0; i < other.nonSubmittedRequests.size(); i++){
        Model& modelForClone = this->findModelInThisModels(other.nonSubmittedRequests[i]->getModel().getModelId()); // otherwise it uses the model of the other server
        this->nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(modelForClone));
    }
        
    for (size_t i = 0; i < other.waitingRequests.size(); i++){
        Model& modelForClone = this->findModelInThisModels(other.waitingRequests[i]->getModel().getModelId());
        this->waitingRequests.push_back(other.waitingRequests[i]->clone(modelForClone));
    }
        
    for (size_t i = 0; i < other.activeRequests.size(); i++){
        Model& modelForClone = this->findModelInThisModels(other.activeRequests[i].request->getModel().getModelId());
        this->activeRequests.push_back({other.activeRequests[i].request->clone(modelForClone), other.activeRequests[i].gpuSlot});
    }
    if (other.policy != nullptr){
        this->policy = other.policy->clone();
    } else{
        this->policy = nullptr;
    }
    
}

// move constructor: take other's resources and leave other empty (safe to destroy)
// FIX: gpus(other.gpus) COPIED every GPU (cloning all its blocks) instead of moving it.
// std::move makes the vector steal other's buffer: no block is copied.
Server::Server(Server&& other) : gpus(std::move(other.gpus)), models(other.models), 
                nonSubmittedRequests(other.nonSubmittedRequests), waitingRequests(other.waitingRequests), 
                activeRequests(other.activeRequests), policy(other.policy), cycle(other.cycle) {
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.policy = nullptr;
    other.cycle = 0;
}

// destructor: the server owns models, requests and policy -> delete them all
Server::~Server() {
    this->clear();
}

// copy assignment: free what we own, then deep-copy other
Server& Server::operator=(const Server& other) {
    if(&other != this) {
        this->clear();
        this->gpus.clear();
        for (size_t i = 0; i < other.gpus.size(); i++)
            this->gpus.push_back(GPU(other.gpus[i]));
        this->models.clear();
        for (size_t i = 0; i < other.models.size(); i++)
            this->models.push_back(other.models[i]->clone());
        this->nonSubmittedRequests.clear();
        for (size_t i = 0; i < other.nonSubmittedRequests.size(); i++){
            Model& modelForClone = this->findModelInThisModels(other.nonSubmittedRequests[i]->getModel().getModelId());
            this->nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(modelForClone));
        }
        this->waitingRequests.clear();
        for (size_t i = 0; i < other.waitingRequests.size(); i++){
            Model& modelForClone = this->findModelInThisModels(other.waitingRequests[i]->getModel().getModelId());
            this->waitingRequests.push_back(other.waitingRequests[i]->clone(modelForClone));
        }
        this->activeRequests.clear();
        for (size_t i = 0; i < other.activeRequests.size(); i++){
            Model& modelForClone = this->findModelInThisModels(other.activeRequests[i].request->getModel().getModelId());
            this->activeRequests.push_back({other.activeRequests[i].request->clone(modelForClone), other.activeRequests[i].gpuSlot});
        }

        if (other.policy != nullptr){
            this->policy = other.policy->clone();
        } else{
            this->policy = nullptr;
        }
        this->cycle = other.cycle;
    }
    return *this;
}

// move assignment: free what we own, then take other's resources
Server& Server::operator=(Server&& other) {
    if(&other != this) {
        this->clear();
        this->gpus = std::move(other.gpus); // FIX: was a copy of every GPU (see move constructor)
        other.gpus.clear();
        this->models = other.models;
        other.models.clear();
        this->nonSubmittedRequests = other.nonSubmittedRequests;
        other.nonSubmittedRequests.clear();
        this->waitingRequests = other.waitingRequests;
        other.waitingRequests.clear();
        this->activeRequests = other.activeRequests;
        other.activeRequests.clear();

        // changed policy moving to be the same as move contructor
        this->policy = other.policy;
        other.policy = nullptr;
        this->cycle = other.cycle;
        other.cycle = 0;
    }
    return *this;
}

// Runs cycles until nothing is left, then prints the summary line.
void Server::serve() {
    while (step())
    {}
    //print summary
    int cacheHits(0), evictions(0);
    for (size_t i = 0; i < gpus.size(); i++){
        cacheHits += gpus[i].getCacheHits();
        evictions += gpus[i].getEvictions();
    }
    
    cout << "summary: cycles=" << this->cycle << " cache_hits=" << cacheHits << " evictions=" << evictions << endl;
}

// One cycle: 1. arrivals (reject or wait)  2. admission in policy order  3. act + finish
bool Server::step() {
    bool activeCycle = (nonSubmittedRequests.size() + waitingRequests.size() + activeRequests.size()) > 0;
    if (!activeCycle){
        return false; // no request is left so just return false
    }
    // --- 1. arrivals: requests of this cycle are rejected or move to waiting ---
    for (size_t i = 0; i < nonSubmittedRequests.size(); i++)
    {
        if(nonSubmittedRequests[i]->getAdmissionCycle() <= cycle) { //maybe <= for safty?
            if(checkIfFits(i)) {
                Request* request = nonSubmittedRequests[i];
                waitingRequests.push_back(request);
                //nonSubmittedRequests.erase(nonSubmittedRequests.begin() + i);//move row outside if?
                //move to waiting
            }
            else {
                cout << "rejected " << nonSubmittedRequests[i]->getId() << " cycle=" << cycle << endl;
                delete nonSubmittedRequests[i]; //do i need this delete?
                //do i need to decrease index?
            }
            nonSubmittedRequests.erase(nonSubmittedRequests.begin() + i);
            i--;
        }
    }
    // --- 2. admission ---
    // The policy gets const pointers (it may only read) and returns the order to examine.
    vector<const Request*> constRequestQueue (waitingRequests.begin(), waitingRequests.end());
    vector<int> examinationOrder = policy->choose(constRequestQueue, gpus);
    
    vector<Request*> waitingCopy;
    for (size_t i = 0; i < examinationOrder.size(); i++)
        waitingCopy.push_back(waitingRequests[examinationOrder[i]]);
    waitingRequests = waitingCopy;

    for (size_t i = 0; i < waitingRequests.size(); i++)
    {
        if(waitingRequests[i]->examine(*this)) { // double dispatch: examine calls back Server::Administer
            waitingRequests.erase(waitingRequests.begin() + i);
            i--;
        }
    }
    
    // --- 3. every active request does one unit of work, in activation order ---
    for (size_t i = 0; i < activeRequests.size(); i++)
    {
        activeRequests[i].request->act(gpus[activeRequests[i].gpuSlot]);

        if(activeRequests[i].request->finished()) {
            cout << "finished " << activeRequests[i].request->getId() << " cycle=" << cycle << " gpu=" << 
                activeRequests[i].gpuSlot << ": " << activeRequests[i].request->getOutput() << endl;
            activeRequests[i].request->deallocateMemory(gpus[activeRequests[i].gpuSlot]);
            delete activeRequests[i].request;
            activeRequests.erase(activeRequests.begin() + i);
            i--;
        }
    }
    if(activeCycle)
        cycle++;
    
    return activeCycle;
}

// Rejection check: compare the blocks the request holds at the end of its run
// (getBlocksForMemory(getMaxNeededMemory())) with the number of slots of each GPU.
bool Server::checkIfFits(size_t slot) {
    size_t requestSize = nonSubmittedRequests[slot]->getMaxNeededMemory();
    bool fits = false;
    for (size_t i = 0; i < gpus.size() && !fits; i++)
    {
        if(gpus[i].getBlockNum() >= gpus[i].getBlocksForMemory(requestSize))
            fits = true;
    }
    return fits;
}

// Admission of a generative request (spec 4.1). It fits a GPU if
//   new blocks + idle cached blocks it will acquire <= availableSlots().
// Among the GPUs where it fits: most cached prefix blocks, then fewest needed blocks,
// then the lower index. If another GPU has a longer cached prefix, copy it first.
bool Server::Administer(GenerativeRequest* request) {
    bool administered(false);
    size_t slot(0);
    size_t longestSlot(0);
    bool foundLongerPrefix(false);

    for (size_t i = 0; i < gpus.size(); i++)
    {
        bool availableMemory = false;
        availableMemory = gpus[i].getBlocksForMemory(request->getNeededMemory(gpus[i])) + request->getNeededIdleBlocks(gpus[i]) <= gpus[i].availableSlots();
        
        if(availableMemory) {
            if(!administered) {
                administered = true;
                slot = i;
            }
            else if(request->getNeededMemory(gpus[slot]) > request->getNeededMemory(gpus[i])) 
                slot = i;
            else if(request->getNeededMemory(gpus[slot]) == request->getNeededMemory(gpus[i]) &&
                    request->getNeededIdleBlocks(gpus[slot]) > request->getNeededIdleBlocks(gpus[i])) 
                slot = i;
        }
        else if((!foundLongerPrefix && (!administered || request->getNeededMemory(gpus[slot]) > request->getNeededMemory(gpus[i]))) ||
                    (foundLongerPrefix && request->getNeededMemory(gpus[longestSlot]) > request->getNeededMemory(gpus[i]))){
            longestSlot = i;
            foundLongerPrefix = true;
        }
    }
    if(administered) {
        RequestManager manager{request, slot};
        activeRequests.push_back(manager);
        if(foundLongerPrefix && request->getNeededMemory(gpus[slot]) > request->getNeededMemory(gpus[longestSlot]))
            gpus[slot].copyMemoryFromOtherGPU(gpus[longestSlot], request->findLongestPrefix(gpus[longestSlot]).blockIds);
        request->reserveMemory(gpus[slot]);
        //need to copy blocks from other gpus
        //need to reserve memory
    }

    return administered;
}

// Admission of an embedding request: no cache, it needs its workspace blocks only.
bool Server::Administer(EmbeddingRequest* request) {
    bool administered = false;
    for (size_t i = 0; i < gpus.size() && !administered; i++)
    {
        if(gpus[i].availableSlots() >= gpus[i].getBlocksForMemory(request->getMaxNeededMemory())) {
            RequestManager manager{request, i};
            activeRequests.push_back(manager);
            request->reserveMemory(gpus[i]);
            //need to reserve memory
            administered = true;
        }  //maxNeededMemory == neededMemory for embedding
    }
    return administered;
}

// Deletes everything the server owns. (The GPUs are values: the vector destroys them.)
void Server::clear() {
    for (size_t i = 0; i < models.size(); i++)
        delete models[i];
    for (size_t i = 0; i < nonSubmittedRequests.size(); i++)
        delete nonSubmittedRequests[i];
    for (size_t i = 0; i < waitingRequests.size(); i++)
        delete waitingRequests[i];
    for (size_t i = 0; i < activeRequests.size(); i++)
        delete activeRequests[i].request;
    delete policy;
}

Model& Server::findModelInThisModels(std::string modelId){
    for (size_t i = 0; i < this->models.size(); i++)
    {
        if (models[i]->getModelId() == modelId){
            return *models[i];
        }
    }
    throw std::invalid_argument("no model matching id");
}

/*void Server::tryToSubmit(size_t slot) {
    bool submited = false;
    Request* request = waitingRequests[slot];
    GPU& best = gpus[0];
    for (size_t i = 0; i < gpus.size() && !submited; i++)
    {
        
        //maybe double dispatch?
        if(waitingRequests[slot]->getNeededMemory(gpus[i]) <= gpus[i].availableSlots()) {   //need to make sure i dont overfill because of caching
            submited = true;
            //need to think about how gpus manage requests
            //maybe gpus have to track their requests?
            //also need to think about prefix finding
        }
    }
}*/