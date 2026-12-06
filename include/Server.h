/*
 * Server.h - the main class of the simulation (spec 4.1, 4.4.1).
 *
 * The server runs in cycles. Each cycle (step()):
 *   1. arrivals: requests whose admissionCycle == cycle leave nonSubmittedRequests;
 *      a request that can never fit any GPU is rejected (printed and deleted),
 *      the others go to waitingRequests.
 *   2. admission: the policy orders the waiting requests; each one that fits a GPU
 *      becomes active (it may first copy a cached prefix from another GPU).
 *   3. work: every active request calls act() once; finished ones print a line,
 *      free their memory and are deleted.
 *
 * Ownership: the Server owns its GPUs (by value), its models, its requests and its policy
 * (by pointer, created with new) -> it needs the Rule of 5. A copy must be DEEP, and the
 * copied requests must point to the copied models.
 */
#ifndef SERVER_H_
#define SERVER_H_

#include <vector>
#include <string>

#include "GPU.h"
#include "Request.h"

// ---- Config: what readConfig (supplied) returns from the JSON file ----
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

// Our addition: an active request + the index of the GPU it runs on.
struct RequestManager {
    Request* request;   // owned by the Server
    size_t gpuSlot;     // index in `gpus` (not a memory slot)
};

class Model;
class SchedulingPolicy;

class Server{
private:
    Config readConfig(std::string configPath) const;   // supplied - do not change
    // true if request nonSubmittedRequests[slot] can fit at least one GPU (rejection check).
    bool checkIfFits(size_t slot);
    // Deletes everything the server owns (models, requests, policy). Used by ~Server and operator=.
    void clear();
    // for cloning, find the Model in this models (otherwise the cloned requests point to the
    // original's models, which become dangling when the original server is deleted)
    Model& findModelInThisModels(std::string modelId);

    std::vector<GPU> gpus;                      // by value: copying the vector copies each GPU
    std::vector<Model*> models;                 // owned
    std::vector<Request*> nonSubmittedRequests; // owned; pending (not arrived yet)
    std::vector<Request*> waitingRequests;      // owned; arrived, waiting for memory
    std::vector<RequestManager> activeRequests; // owned; running, in activation order
    SchedulingPolicy* policy;                   // owned (polymorphic -> pointer)
    int cycle;                                  // current cycle number
public:
    // Reads the config file and creates the GPUs, models, requests and policy.
    Server(std::string configPath);
    // Rule of 5. After a move, the moved-from server has nothing and cycle 0.
    Server(const Server& other);
    Server(Server&& other);
    ~Server();
    Server& operator=(const Server& other);
    Server& operator=(Server&& other);
    //need to complete rule of 5
    // Runs ONE cycle and returns true; returns false (and does nothing) if no request is left.
    bool step();    //need to finish
    // Calls step() until it returns false, then prints the summary line.
    void serve();   //need to run outputs

    // Our addition, called back by request->examine(*this) (double dispatch).
    // Tries to admit the request to a GPU. Returns true if it was admitted.
    bool Administer(GenerativeRequest* request);
    bool Administer(EmbeddingRequest* request);
};

#endif