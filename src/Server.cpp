#include <iostream>
#include <fstream>
#include <stdexcept>
#include "json.hpp"

#include "Server.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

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

Server::Server(const Server& other) : gpus(other.gpus), models(other.models), 
                nonSubmittedRequests(other.nonSubmittedRequests), waitingRequests(other.waitingRequests), 
                activeRequests(other.activeRequests), policy(nullptr), cycle(other.cycle) {
    this->policy = other.policy->clone();
}

void Server::serve() {
    while (step())
    {
        cycle++;
    }
    //print summery
    cout << "summery: cycles = " << this->cycle << "cache hits = " << "evictions = " << endl;
}

bool Server::step() {
    for (size_t i = 0; i < nonSubmittedRequests.size(); i++)
    {
        if(nonSubmittedRequests[i]->getAdmissionCycle() == cycle) { //maybe <= for safty?
            if(checkIfFits(i)) {
                Request* request = nonSubmittedRequests[i];
                waitingRequests.push_back(request);
                //nonSubmittedRequests.erase(nonSubmittedRequests.begin() + i);//move row outside if?
                //move to waiting
            }
            else {
                delete nonSubmittedRequests[i]; //do i need this delete?
                //do i need to decrease index?
            }
            nonSubmittedRequests.erase(nonSubmittedRequests.begin() + i);
            i--;
        }
    }
    vector<const Request*> constRequestQueue (waitingRequests.begin(), waitingRequests.end());
    vector<int> examinationOrder = policy->choose(constRequestQueue, gpus);
    
    vector<Request*> waitingCopy;
    for (size_t i = 0; i < examinationOrder.size(); i++)
        waitingCopy.push_back(waitingRequests[examinationOrder[i]]);
    waitingRequests = waitingCopy;

    for (size_t i = 0; i < waitingRequests.size(); i++)
    {
        if(waitingRequests[i]->examine(*this)) {
            waitingRequests.erase(waitingRequests.begin() + i);
            i--;
        }
    }
    
    for (size_t i = 0; i < activeRequests.size(); i++)
    {
        if(!activeRequests[i].request->finished())
            activeRequests[i].request->act(gpus[activeRequests[i].gpuSlot]);
        else {
            cout << "finished " << activeRequests[i].request->getId() << " cycle = " << cycle << " gpu = " << 
                activeRequests[i].gpuSlot << " output: " << activeRequests[i].request->getOutput() << endl;
            activeRequests[i].request->deallocateMemory(gpus[activeRequests[i].gpuSlot]);
            delete activeRequests[i].request;
            activeRequests.erase(activeRequests.begin() + i);
            i--;
        }
    }
    
    return (nonSubmittedRequests.size() + waitingRequests.size() + activeRequests.size()) > 0;
}

bool Server::checkIfFits(size_t slot) {
    size_t requestSize = nonSubmittedRequests[slot]->getMaxNeededMemory();
    bool fits = false;
    for (size_t i = 0; i < gpus.size() && !fits; i++)
    {
        if(gpus[i].getBlockNum() >= requestSize)
            fits = true;
    }
    return fits;
}

bool Server::Administer(GenerativeRequest* request) {
    bool administered = false;
    size_t slot = 0;

    for (size_t i = 0; i < gpus.size(); i++)
    {
        bool availableMemory = false;
        availableMemory = gpus[i].getBlocksForMemory(request->getNeededMemory(gpus[i])) + request->getNeededIdleBlocks(gpus[i]) <= gpus[i].availableSlots();
        if(!administered) {
            if(availableMemory) {
                administered = true;
                slot = i;
            }
        }
        else if(availableMemory) {
            if(request->getNeededMemory(gpus[slot]) > request->getNeededMemory(gpus[i])) 
                slot = i;
            else if(request->getNeededMemory(gpus[slot]) == request->getNeededMemory(gpus[i]) &&
                    request->getNeededIdleBlocks(gpus[slot]) > request->getNeededIdleBlocks(gpus[i])) 
                slot = i;
        }
    }
    if(administered) {
        RequestManager manager{request, slot};
        activeRequests.push_back(manager);
        request->reserveMemory(gpus[slot]);
        //need to copy blocks from other gpus
        //need to reserve memory
    }

    return administered;
}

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