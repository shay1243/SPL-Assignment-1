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
     */
    Model(const std::string& id, std::size_t embeddingSize);

    /**
     * @brief Computes the (fake) KV vector of the last token and writes it into GPU memory.
     *        Hashes modelId + all tokens (joined by spaces) with mixString, then makes
     *        embeddingSize numbers in [-1000, 1000] from that hash.
     *        Same model + same token sequence -> always the same vector (deterministic).
     * @param tokens - the WHOLE sequence so far (not just the newest token)
     * @param gpu    - the GPU to write into (via gpu.writeToBlock)
     * @param slot   - which memory block to write into
     * @param offset - where inside the block the vector starts
     * @note Supplied by the course - do not change. Called by Request::act.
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

    /**
     * @brief One step of the FNV-1a hash: mixes one byte into the hash state.
     *        (XOR the byte in, then multiply by the FNV prime 1099511628211.)
     * @param state - the hash value so far
     * @param byte  - the next byte to mix in
     * @return the new hash value
     * @note Supplied by the course - do not change. Only called by mixString.
     */
    std::uint64_t mixByte(std::uint64_t state, unsigned char byte) const;

    /**
     * @brief Mixes a whole string into the hash state, byte by byte (using mixByte).
     *        First it mixes the 8 bytes of the string's length, then each character.
     *        The length prefix keeps ("ab","c") and ("a","bc") from giving the same hash.
     * @param state - the hash value so far
     * @param text  - the string to mix in
     * @return the new hash value
     * @note Supplied by the course - do not change. Only called by generateTokenEmbedding.
     */
    std::uint64_t mixString(std::uint64_t state, const std::string& text) const;


    static bool notAlphanumericOrSpace(char c);
};

#endif