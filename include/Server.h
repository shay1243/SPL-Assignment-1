#ifndef SERVER_H_
#define SERVER_H_

#include <vector>
#include <string>

#include "GPU.h"
#include "Request.h"

struct GPUConfig{
    std::size_t memoryBytes;
};

struct ModelConfig{
    std::string id;
    std::size_t embeddingSize;
};

enum class RequestType { Generative, TextEmbedder };

struct RequestConfig{
    std::size_t id;
    RequestType type;
    std::string modelId;
    int admissionCycle;
    std::string prompt;
    std::string scriptedOutput;
    size_t maxOutputTokens;
};

struct Config{
    std::size_t blockSize;
    std::vector<GPUConfig> gpus;
    std::vector<ModelConfig> models;
    std::vector<RequestConfig> requests;
    std::string policy;
};

struct RequestManager {
    Request* request;
    size_t gpuSlot;
};

class Model;
class SchedulingPolicy;

class Server{
private:
    Config readConfig(std::string configPath) const;
    bool checkIfFits(size_t slot);
    void clear();

    std::vector<GPU> gpus;
    std::vector<Model*> models;
    std::vector<Request*> nonSubmittedRequests;
    std::vector<Request*> waitingRequests;
    std::vector<RequestManager> activeRequests;
    SchedulingPolicy* policy;
    int cycle;
public:
    Server(std::string configPath);
    Server(const Server& other);
    Server(Server&& other);
    ~Server();
    Server& operator=(const Server& other);
    Server& operator=(Server&& other);
    //need to complete rule of 5
    bool step();    //need to finish
    void serve();   //need to run outputs

    bool Administer(GenerativeRequest* request);
    bool Administer(EmbeddingRequest* request);
};

#endif