#ifndef REQUEST_H_
#define REQUEST_H_

#include <string>
#include <vector>

#include "Model.h"
#include "GPU.h"

class Server;

struct Address {
    size_t slot;
    size_t offset;
    Address(size_t s, size_t o) : slot(s), offset(o){}
};

class Request{
protected:
    int id;
    int admissionCycle;
    std::size_t currentToken;
    std::size_t reservedBlocks;
    const Model& model;
    std::vector<std::string> tokens;
    std::vector<std::size_t> memoryBlocks;
    Address activeLocation;
    
public:
    Request(int id, const Model& model, int admissionCycle, std::string prompt);    //done
    Request(const Request& request, const Model& model);
    virtual ~Request() = default;
    virtual std::size_t getNeededMemory(const GPU& gpu) const=0;    //done
    virtual std::size_t getMaxNeededMemory() const=0;   //done
    virtual std::vector<std::string> getCacheableTokens() const=0;  //done
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const = 0;    //done
    virtual Request* clone(const Model& model) const = 0;
    void deallocateMemory(GPU& gpu);    //done
    virtual void act(GPU& gpu)=0;   //done
    virtual bool finished() const = 0;  //needs rework
    virtual void reserveMemory(GPU& gpu) = 0;
    virtual std::string getOutput() const = 0;
    virtual std::size_t getNeedToUnreserve() const {return reservedBlocks - memoryBlocks.size();};
    int getId() const {return this->id;};
    const Model& getModel() const {return this->model;};
    int getAdmissionCycle() const {return this->admissionCycle;};

    virtual bool examine(Server& server) = 0;
};

class GenerativeRequest: public Request{
private:
    std::size_t cachedBlocks;
    std::size_t maxOutputTokens;
    std::string scriptedOutput;
    std::vector<std::string> sentTokens;
    bool isDecoding;
    
public:
    GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens);
    GenerativeRequest(const GenerativeRequest& request, const Model& model);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    virtual std::size_t getNeededMemory(const GPU& gpu) const;
    virtual std::size_t getMaxNeededMemory() const {return (tokens.size() + maxOutputTokens)*model.getEmbeddingSize();};
    virtual void reserveMemory(GPU& gpu);
    virtual std::vector<std::string> getCacheableTokens() const {return this->tokens;};
    virtual std::string getOutput() const;
    virtual void act(GPU& gpu);
    virtual Request* clone(const Model& model) const;
    virtual bool finished() const;

    virtual bool examine(Server& server);
    size_t getNeededIdleBlocks(const GPU& gpu) const;
    PrefixMatch findLongestPrefix(GPU& gpu);
};

class EmbeddingRequest: public Request{
public:
    EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt);
    EmbeddingRequest(const EmbeddingRequest& request, const Model& model);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    virtual std::size_t getNeededMemory(const GPU& gpu) const {return this->getMaxNeededMemory();};
    virtual std::size_t getMaxNeededMemory() const {return model.getEmbeddingSize() * 2;};
    virtual void reserveMemory(GPU& gpu);
    virtual std::string getOutput() const;
    virtual std::vector<std::string> getCacheableTokens() const {return std::vector<std::string>();};
    virtual void act(GPU& gpu);
    virtual Request* clone(const Model& model) const;
    virtual bool finished() const {return this->currentToken == tokens.size();};

    virtual bool examine(Server& server);

private:
    std::vector<int> calculatedVectors;
};

#endif