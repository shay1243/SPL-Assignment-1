// Unit tests for GenerativeRequest and EmbeddingRequest (spec 4.4.5).
// They use a real GPU, so run test_GPU first: if the GPU tests fail, fix those first.
//
// Setup in most tests: model "m" with embedding 2, GPU with blockSize 4 -> t = 2 tokens per block.
// Expected embedding numbers come from tests/tools/embed_ref (a copy of the supplied hash),
// not from our code.
#include "mini_test.h"
#include "GPU.h"
#include "Request.h"

// Calls act() until finished(). Returns how many acts it took (-1 if it never finishes).
static int runToEnd(Request& r, GPU& g) {
    int acts = 0;
    while (!r.finished()) {
        if (acts == 50) return -1;
        STEP("act() number " + std::to_string(acts + 1) + " of request " + std::to_string(r.getId()));
        r.act(g);
        acts++;
    }
    return acts;
}

// =================== GenerativeRequest ===================

TEST(genGetters, "generative: getters, getMaxNeededMemory = e * (n + m)") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(10, m, 3, "a b c", "x y", 2);
    CHECK_EQ(r.getId(), 10);
    CHECK_EQ(r.getAdmissionCycle(), 3);
    CHECK(&r.getModel() == &m);
    CHECK_EQ(r.getMaxNeededMemory(), 10u);       // (3 + 2) * 2
    CHECK_EQ(r.getNeededMemory(g), 10u);         // nothing cached
    CHECK_EQ(r.getCacheableTokens(), (Words{"a", "b", "c"}));
    CHECK(!r.finished());
}

TEST(genTokenized, "the prompt is tokenized (punctuation removed)") {
    Model m("m", 2);
    GenerativeRequest r(1, m, 0, "Hello, world!", "", 0);
    CHECK_EQ(r.getCacheableTokens(), (Words{"Hello", "world"}));
}

TEST(genReserve, "reserveMemory reserves ceil(e*(n+m) / blockSize) blocks") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    CHECK_EQ(g.availableSlots(), 5u);            // 10 ints -> 3 blocks
}

TEST(genRun, "one act per token: \"a b c\" + \"x y\" -> 5 acts, output \"x y\"") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 5);
    CHECK_EQ(r.getOutput(), "x y");
}

TEST(genSlotsWhileRunning, "while running, availableSlots stays the same (blocks come out of the reservation)") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    for (int i = 1; i <= 5 && !r.finished(); ++i) {
        STEP("act " + std::to_string(i));
        r.act(g);
        CHECK_EQ(g.availableSlots(), 5u);
    }
}

TEST(genDeallocate, "after deallocateMemory: all slots free, the FULL blocks stay cached") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    runToEnd(r, g);
    CHECK_EQ(r.getNeedToUnreserve(), 0u);        // 3 reserved, 3 used: [a b] [c x] [y]
    STEP("deallocateMemory");
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
    PrefixMatch p = g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "x", "y"});
    CHECK_EQ(p.matchedTokens, 4u);               // [a b] and [c x]; [y] was half full -> deleted
}

TEST(genTruncate, "output is cut at max_output_tokens: 4 acts, \"alpha beta\"") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "one two", "alpha beta gamma delta", 2);
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 4);
    CHECK_EQ(r.getOutput(), "alpha beta");
    r.deallocateMemory(g);
}

TEST(genShortScript, "script shorter than max: stops when the script runs out") {
    // Assumption from TRACES.md (test 03): check the forum.
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "hello", "hi", 5);
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 2);
    CHECK_EQ(r.getOutput(), "hi");
    CHECK_EQ(r.getNeedToUnreserve(), 2u);        // reserved 3 (6 tokens), used 1
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
}

TEST(genZeroMax, "max_output_tokens 0: only the prompt, output \"\"") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "only prompt", "ignored words", 0);
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 2);
    CHECK_EQ(r.getOutput(), "");
    r.deallocateMemory(g);
}

TEST(genOutputPunctuation, "the output is the TOKENIZED script: \"Hello, world!\" -> \"Hello world\"") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "q", "Hello, world!", 5);
    r.reserveMemory(g);
    runToEnd(r, g);
    CHECK_EQ(r.getOutput(), "Hello world");
    r.deallocateMemory(g);
}

TEST(genPromptKept, "after decoding, the PROMPT is still the cacheable tokens") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    runToEnd(r, g);
    CHECK_EQ(r.getCacheableTokens(), (Words{"a", "b", "c"}));
    CHECK_EQ(r.getMaxNeededMemory(), 10u);
    r.deallocateMemory(g);
}

TEST(genCacheHit, "cache hit: skips the cached tokens, reserves less, never writes into cached blocks") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r1(1, m, 0, "a b c d", "z", 1);
    r1.reserveMemory(g);
    runToEnd(r1, g);
    r1.deallocateMemory(g);                      // cached: [a b], [a b c d]
    PrefixMatch p = g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d", "e"});
    CHECK_EQ(p.matchedTokens, 4u);
    if (p.blockIds.size() != 2) return;          // GPU / r1 bug: nothing more to test here
    int before0 = g.readFromBlock(p.blockIds[0], 1);
    int before1 = g.readFromBlock(p.blockIds[1], 1);

    GenerativeRequest r2(2, m, 1, "a b c d e", "f", 1);
    CHECK_EQ(r2.getNeededMemory(g), 4u);         // (5 + 1 - 4) * 2
    STEP("r2.reserveMemory");
    r2.reserveMemory(g);
    CHECK_EQ(g.availableSlots(), 5u);            // 8 - 1 reserved - 2 cached now active
    CHECK_EQ(runToEnd(r2, g), 2);                // only "e" and "f"
    CHECK_EQ(r2.getOutput(), "f");
    CHECK_EQ(g.readFromBlock(p.blockIds[0], 1), before0);
    CHECK_EQ(g.readFromBlock(p.blockIds[1], 1), before1);
    CHECK_EQ(r2.getNeedToUnreserve(), 0u);       // reserved 1, used 1 (cached blocks were never reserved)
    STEP("r2.deallocateMemory");
    r2.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
}

TEST(genClone, "clone(model2): same id/cycle/needs, points to model2, deletable through Request*") {
    Model m("m", 2), m2("m", 2);
    GenerativeRequest r(7, m, 4, "a b c", "x y", 2);
    STEP("r.clone(m2)");
    Request* c = r.clone(m2);
    CHECK(c != &r);
    CHECK_EQ(c->getId(), 7);
    CHECK_EQ(c->getAdmissionCycle(), 4);
    CHECK(&c->getModel() == &m2);
    CHECK_EQ(c->getMaxNeededMemory(), 10u);
    CHECK_EQ(c->getCacheableTokens(), (Words{"a", "b", "c"}));
    delete c;
}

TEST(genCloneMidRun, "a clone made MID-RUN continues the same (uses GPU copy)") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "a b c", "x y", 2);
    r.reserveMemory(g);
    r.act(g);
    r.act(g);
    r.act(g);                                    // prompt done, decoding starts
    STEP("copy the GPU and clone the request");
    GPU g2(g);
    Request* c = r.clone(m);
    CHECK_EQ(runToEnd(r, g), 2);
    CHECK_EQ(runToEnd(*c, g2), 2);
    CHECK_EQ(c->getOutput(), "x y");
    STEP("deallocate the clone on the copied GPU");
    c->deallocateMemory(g2);
    CHECK_EQ(g2.availableSlots(), 8u);
    // availableSlots alone is not enough: two unsigned wrap-arounds can cancel out.
    // So also check that the clone released EVERY block (the GPU copy restored their refCounts)
    // and that it gave its blocks the right keys (it needs the tokens the original had seen).
    for (std::size_t s = 0; s < 8; ++s) CHECK(!g2.isBlockActive(s));
    CHECK_EQ(g2.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "x", "y"}).matchedTokens, 4u);
    r.deallocateMemory(g);
    delete c;
}

TEST(genCloneMidRunCached, "a clone made MID-RUN after a cache hit releases everything on the copied GPU") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r1(1, m, 0, "a b c d", "", 0);
    r1.reserveMemory(g);
    runToEnd(r1, g);
    r1.deallocateMemory(g);                      // cached: [a b], [a b c d]
    GenerativeRequest r(2, m, 1, "a b c d e", "f", 1);
    r.reserveMemory(g);                          // acquires the 2 cached blocks, reserves 1
    r.act(g);                                    // "e" -> new block
    STEP("copy the GPU and clone the request");
    GPU g2(g);
    Request* c = r.clone(m);
    CHECK_EQ(runToEnd(*c, g2), 1);               // only "f" is left
    CHECK_EQ(c->getOutput(), "f");
    CHECK_EQ(c->getNeedToUnreserve(), 0u);
    STEP("deallocate the clone on the copied GPU");
    c->deallocateMemory(g2);
    for (std::size_t s = 0; s < 8; ++s) CHECK(!g2.isBlockActive(s));
    CHECK_EQ(g2.availableSlots(), 8u);
    runToEnd(r, g);
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
    delete c;
}

TEST(genFullyCached, "the WHOLE prompt is cached: the first act is already an output token") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r1(1, m, 0, "a b c d", "", 0);
    r1.reserveMemory(g);
    runToEnd(r1, g);
    r1.deallocateMemory(g);                      // cached: [a b], [a b c d]
    GenerativeRequest r2(2, m, 1, "a b c d", "x y", 2);
    CHECK_EQ(r2.getNeededMemory(g), 4u);         // (4 + 2 - 4) * 2
    STEP("r2.reserveMemory");
    r2.reserveMemory(g);
    CHECK_EQ(g.availableSlots(), 5u);            // 8 - 2 cached now active - 1 reserved
    CHECK_EQ(runToEnd(r2, g), 2);                // "x" and "y"
    CHECK_EQ(r2.getOutput(), "x y");
    CHECK_EQ(r2.getNeedToUnreserve(), 0u);
    STEP("r2.deallocateMemory");
    r2.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d", "x", "y"}).matchedTokens, 6u);
}

TEST(genEmptyScript, "empty script with max 3: stops after the prompt, output \"\"") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "hello", "", 3);
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 1);
    CHECK_EQ(r.getOutput(), "");
    CHECK_EQ(r.getNeedToUnreserve(), 1u);        // reserved 2 (4 tokens), used 1
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
}

TEST(genEmptyPrompt, "a prompt with no tokens (\"!!!\"): every act is an output token") {
    Model m("m", 2);
    GPU g(8, 4);
    GenerativeRequest r(1, m, 0, "!!!", "Hi there", 2);
    CHECK(r.getCacheableTokens().empty());
    CHECK_EQ(r.getMaxNeededMemory(), 4u);        // (0 + 2) * 2
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 2);
    CHECK_EQ(r.getOutput(), "Hi there");
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
}

// =================== EmbeddingRequest ===================

TEST(embGetters, "embedding: needs 2*e ints, nothing cacheable") {
    Model e("e", 2);
    GPU g(8, 4);
    EmbeddingRequest r(20, e, 1, "hello world test");
    CHECK_EQ(r.getId(), 20);
    CHECK_EQ(r.getAdmissionCycle(), 1);
    CHECK_EQ(r.getMaxNeededMemory(), 4u);
    CHECK_EQ(r.getNeededMemory(g), 4u);
    CHECK(r.getCacheableTokens().empty());
    CHECK(!r.finished());
}

TEST(embReserve, "reserveMemory reserves AND allocates the workspace") {
    Model e("e", 4);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "hi");
    STEP("reserveMemory");
    r.reserveMemory(g);
    CHECK_EQ(g.availableSlots(), 6u);            // 2*4 = 8 ints -> 2 blocks
    CHECK(g.isBlockActive(0));
    CHECK(g.isBlockActive(1));
}

TEST(embOutput4, "\"hi\", embedding 4 -> [347, -703, 613, -301]") {
    Model e("e", 4);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "hi");
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 1);
    CHECK_EQ(r.getOutput(), "[347, -703, 613, -301]");
    r.deallocateMemory(g);
}

TEST(embMean, "3 tokens: one act each; output = mean per dimension -> [-298, 59]") {
    Model e("e", 2);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "hello world test");
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 3);
    CHECK_EQ(r.getOutput(), "[-298, 59]");
    r.deallocateMemory(g);
}

TEST(embPunctuation, "\"hi, there!\" is the same as \"hi there\" -> [-243, -412]") {
    Model e("e", 2);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "hi, there!");
    r.reserveMemory(g);
    CHECK_EQ(runToEnd(r, g), 2);
    CHECK_EQ(r.getOutput(), "[-243, -412]");
    r.deallocateMemory(g);
}

TEST(embDeallocate, "after deallocateMemory the workspace is gone (Destroy)") {
    Model e("e", 2);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "solo");
    r.reserveMemory(g);
    runToEnd(r, g);
    CHECK_EQ(r.getNeedToUnreserve(), 0u);
    STEP("deallocateMemory");
    r.deallocateMemory(g);
    CHECK_EQ(g.availableSlots(), 8u);
    CHECK(!g.isBlockActive(0));
    CHECK_EQ(r.getOutput(), "[495, 555]");      // output still works after deallocate
}

TEST(embClone, "clone(model2): same id, points to model2") {
    Model e("e", 2), e2("e", 2);
    EmbeddingRequest r(21, e, 2, "a b");
    Request* c = r.clone(e2);
    CHECK_EQ(c->getId(), 21);
    CHECK_EQ(c->getAdmissionCycle(), 2);
    CHECK(&c->getModel() == &e2);
    delete c;
}

TEST(embCloneMidRun, "a clone made MID-RUN gives the same output (uses GPU copy)") {
    Model e("e", 2);
    GPU g(8, 4);
    EmbeddingRequest r(1, e, 0, "hello world test");
    r.reserveMemory(g);
    r.act(g);
    STEP("copy the GPU and clone the request");
    GPU g2(g);
    Request* c = r.clone(e);
    CHECK_EQ(runToEnd(*c, g2), 2);
    CHECK_EQ(c->getOutput(), "[-298, 59]");
    c->deallocateMemory(g2);
    CHECK_EQ(g2.availableSlots(), 8u);
    runToEnd(r, g);
    r.deallocateMemory(g);
    delete c;
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "Request"); }
