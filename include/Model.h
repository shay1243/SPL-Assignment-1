/**
 * @file Model.h
 * @brief Declares Model: a (fake) language model that turns text into tokens
 *        and tokens into embedding vectors written into GPU memory.
 *
 * A Model is identified by its id and embedding size (numbers per token).
 * Implementations are in src/Model.cpp.
 */
#ifndef MODEL_H_
#define MODEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class GPU;

class Model {
public:

    /**
     * @brief gets a string "text" and breaks down to a vector of tokens
     * @param text - the text to tokenize
     * @return a vector of strings - the tokens.
     */
    std::vector<std::string> tokenizer(std::string text) const;

    /**
     * @brief constructor.
     * @param id - Model ID
     *      embeddingSize - model embedding size
     * @return A new Model.
     * @note Ownership goes to the caller: the caller must `delete` it.
     */
    Model(const std::string& id, std::size_t embeddingSize);

    /**
     * @brief Makes a deep copy of this Model on the heap.
     * @return A pointer to the new Model.
     * @note Ownership goes to the caller: the caller must `delete` it.
     */
    void generateTokenEmbedding(const std::vector<std::string>&, GPU&, size_t, size_t) const;

    /**
     * @brief a getter fo embeddingSize
     * @return this->embeddingSize
     */
    std::size_t getEmbeddingSize() const;
    
    /**
     * @brief getter for modelID
     * @return this->modelID
     */
    std::string getModelId() const;

    /**
     * @brief Makes a deep copy of this Model on the heap.
     * @return A pointer to the new Model.
     * @note Ownership goes to the caller: the caller must `delete` it.
     */
    Model* clone() const;
private:
    std::string modelId;
    std::size_t embeddingSize;

    
    std::uint64_t mixByte(std::uint64_t state, unsigned char byte) const;

    /**
     * @brief a given function that mixes string
     * @return uint64_
     * @note Ownership goes to the caller: the caller must `delete` it.
     */
    std::uint64_t mixString(std::uint64_t state, const std::string& text) const;

    static bool notAlphanumericOrSpace(char c);
};

#endif