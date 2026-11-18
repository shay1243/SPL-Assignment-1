#ifndef REQUEST_H_
#define REQUEST_H_

#include <string>
#include <vector>

class Model;
class GPU;

struct Adress {
    size_t slot;
    size_t offset;
    Adress(size_t s, size_t o) {
        slot = s;
        offset = o;
    }
};

class Request{
protected:
    int id;
    const Model& model;
    int admissionCycle;
    int currentToken;
    std::vector<std::string> tokens;
    std::vector<std::size_t> memoryBlocks;
    Adress activeLocation;
    std::size_t reservedBlocks;
public:
    Request(int id, const Model& model, int admissionCycle, std::string prompt);
    virtual std::size_t getNeededMemory(const GPU& gpu) const=0;
    virtual std::size_t getMaxNeededMemory() const=0;
    virtual std::vector<std::string> getCacheableTokens() const=0;
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const = 0;
    virtual Request* clone(const Model& model) const = 0;
    void deallocateMemory(GPU& gpu);
    virtual void act(GPU& gpu)=0;
    virtual bool finished() const {return currentToken == tokens.size();};
    inline virtual void reserveMemory(GPU& gpu) {
        this->reservedBlocks = this->getMaxNeededMemory();
        gpu.reserve(this->reservedBlocks, *this);
    };
    virtual std::string getOutput() const = 0;
    virtual std::size_t getNeedToUnreserve() const {return reservedBlocks - memoryBlocks.size();};
    int getId() const {return this->id;};
    const Model& getModel() const {return this->model;};
    int getAdmissionCycle() const {return this->admissionCycle;};
};

class GenerativeRequest: public Request{
private:
    std::string scriptedOutput;
    std::size_t maxOutputTokens;
    std::vector<std::string> sentTokens;
public:
    GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    virtual std::size_t getMaxNeededMemory() const {return (tokens.size() + maxOutputTokens)*model.getEmbeddingSize();};
    virtual std::vector<std::string> getCacheableTokens() const {return this->tokens;};
    inline virtual std::string getOutput() const {
        std::string output("");
        for (size_t i = 0; i < maxOutputTokens; i++)
            output += tokens[i];
        return output;
    };
    virtual void act(GPU& gpu);
};

class EmbeddingRequest: public Request{
public:
    EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt);
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const;
    virtual std::size_t getMaxNeededMemory() const {return model.getEmbeddingSize() * 2;};
    virtual std::vector<std::string> getCacheableTokens() const {return std::vector<std::string>();};
    virtual void act(GPU& gpu);
};

#endif