/**
 * @file Model.cpp
 * @brief Implements Model (see Model.h for what each function does).
 */
#include <cstdint>
#include <algorithm>
#include <cctype> // for isalnum

#include "Model.h"
#include "GPU.h"

// ---- Supplied by the course: mixByte, mixString, generateTokenEmbedding. DO NOT CHANGE. ----

std::uint64_t Model::mixByte(std::uint64_t state, unsigned char byte) const {
    state ^= byte;
    state *= 1099511628211ULL;
    return state;
}

std::uint64_t Model::mixString(std::uint64_t state, const std::string& text) const {
    const std::uint64_t length = static_cast<std::uint64_t>(text.size());
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        state = mixByte(state, static_cast<unsigned char>((length >> shift) & 0xFFULL));
    }
    for (unsigned char byte : text) {
        state = mixByte(state, byte);
    }
    return state;
}

// Produces reproducible synthetic vectors for the simulation.
// The constants come from FNV-1a and SplitMix64; these are not real text embeddings.
void Model::generateTokenEmbedding(const std::vector<std::string>& tokens, GPU& gpu, size_t slot,
size_t offset) const {
    // The tokens are hashed joined by single spaces (a token never contains a space).
    std::string token;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            token += " ";
        }
        token += tokens[i];
    }
    // Length-prefix both fields before hashing their bytes with FNV-1a.
    std::uint64_t state = 14695981039346656037ULL;

    state = mixString(state, modelId);
    state = mixString(state, token);



    // Generate one deterministic value per dimension.
    for (std::size_t i = 0; i < embeddingSize; ++i) {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t value = state;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        value ^= value >> 31;
        gpu.writeToBlock(slot, offset + i, static_cast<int>(value % 2001ULL) - 1000);
    }
}




// The fields are set in the initializer list (after the `:`), before the body runs.
Model::Model(const std::string& id, std::size_t embeddingSize) : modelId(id), embeddingSize(embeddingSize){}


std::vector<std::string> Model::tokenizer(std::string text) const {
    //split string by spaces and remove non digit/letter characters

    // fixes peleg:
    //      substr(int index, int length) not start and end
    //      spaces were deleted befor the splitting
    //      remove_if only moves the "removed" stuff to the end and gives the first index of the junk,
    //          added the end index for text.erase
    //      no empty tokens

    std::vector<std::string> tokens;
    size_t end(0), prevEnd(0);   // prevEnd = where the current word starts, end = the space after it
    //text.erase(std::__remove_if(text.begin(), text.end(), isalnum));
    // Step 1: delete all characters except letters, digits and spaces.
    //   remove_if moves the kept characters to the front and returns where the "junk" starts;
    //   erase(junkStart, end) then really removes the junk.
    text.erase(std::remove_if(text.begin(), text.end(), notAlphanumericOrSpace), text.end());
    // Step 2: cut the text at every space.
    //   find returns std::string::npos ("not found") when there is no more space.
    while (prevEnd < text.length() && end != std::string::npos){
        end = text.find(' ', prevEnd);
        if (prevEnd != end){
            if (end != std::string::npos){
                tokens.push_back(text.substr(prevEnd, end-prevEnd));
            } else{
                tokens.push_back(text.substr(prevEnd, text.length()-prevEnd));
            }
        }
        

        prevEnd = end + 1;
    }
    return tokens;
}


std::size_t Model::getEmbeddingSize() const {
    return this->embeddingSize;
}

std::string Model::getModelId() const {
    return this->modelId;
}

bool Model::notAlphanumericOrSpace(char c) {
    // peleg fix: the spaces were removed before splitting - was a problem.
    // now keeping the spaces
    return !(isalnum(static_cast<unsigned char>(c)) || c == ' '); // fix: isalnum gets a unsigned positive byte (char) and some characters are negative
}

Model* Model::clone() const {
    // Both fields are values (string + number), so this copy is already deep.
    // `new` puts it on the heap, so it lives after this function returns.
    return new Model(this->modelId, this->embeddingSize);
}