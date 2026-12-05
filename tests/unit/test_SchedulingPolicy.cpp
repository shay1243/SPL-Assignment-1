// Unit tests for the 3 scheduling policies (spec 4.4.6).
// choose() returns the ORDER to examine the eligible requests: a list of indices into `eligible`.
// Ties: lower request id first.
//
// Uses a GPU (to put cached prefixes in it) and requests, only through simple getters.
// The example with r3..r6 is the example of spec section 4.4.6.
#include "mini_test.h"
#include "GPU.h"
#include "Request.h"
#include "SchedulingPolicy.h"

typedef std::vector<int> Order;

static Model LLAMA("llama", 4);   // embedding 4 + blockSize 4 -> t = 1 token per block
static Model E5("e5", 4);

// A GPU with the cached chain "the", "the cat", "the cat sat" of model llama.
static GPU seededGpu() {
    GPU g(10, 4);
    GenerativeRequest seed(0, LLAMA, 0, "x", "", 0);
    Words prefix;
    const char* words[] = {"the", "cat", "sat"};
    for (int i = 0; i < 3; ++i) {
        prefix.push_back(words[i]);
        g.reserve(1, seed);
        std::size_t s = g.allocateBlock(seed);
        g.assignPrefixToBlock(s, prefix, "llama");
        g.release(s);
    }
    return g;
}

// The spec example.                                           blocks   h (cached prefix)
static GenerativeRequest R3(3, LLAMA, 0, "a dog", "", 3);            // 5     0
static EmbeddingRequest  R4(4, E5, 1, "hi");                         // 2     0 (embedding)
static GenerativeRequest R5(5, LLAMA, 2, "the cat ran", "", 1);      // 4     2
static GenerativeRequest R6(6, LLAMA, 3, "the cat sat down", "", 4); // 8     3

static std::vector<const Request*> specExample() {
    std::vector<const Request*> v;
    v.push_back(&R3); v.push_back(&R4); v.push_back(&R5); v.push_back(&R6);
    return v;
}
static std::vector<const Request*> two(const Request& a, const Request& b) {
    std::vector<const Request*> v;
    v.push_back(&a); v.push_back(&b);
    return v;
}

// ---------------- ArrivalOrderPolicy ----------------

TEST(arrivalSpec, "arrivalOrder, spec example -> {0, 1, 2, 3}") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p = new ArrivalOrderPolicy();
    STEP("choose");
    CHECK_EQ(p->choose(specExample(), gpus), (Order{0, 1, 2, 3}));
    delete p;
}

TEST(arrivalSorts, "arrivalOrder sorts by cycle (not by position in the vector)") {
    std::vector<GPU> gpus(1, GPU(4, 4));
    SchedulingPolicy* p = new ArrivalOrderPolicy();
    CHECK_EQ(p->choose(two(R6, R3), gpus), (Order{1, 0}));   // cycle 3, cycle 0
    delete p;
}

TEST(arrivalTie, "arrivalOrder: same cycle -> lower id first") {
    std::vector<GPU> gpus(1, GPU(4, 4));
    GenerativeRequest a(9, LLAMA, 0, "q", "", 0), b(2, LLAMA, 0, "q", "", 0);
    SchedulingPolicy* p = new ArrivalOrderPolicy();
    CHECK_EQ(p->choose(two(a, b), gpus), (Order{1, 0}));
    delete p;
}

// ---------------- ShortestJobPolicy ----------------

TEST(shortestSpec, "shortestJob, spec example -> {1, 2, 0, 3}") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p = new ShortestJobPolicy();
    CHECK_EQ(p->choose(specExample(), gpus), (Order{1, 2, 0, 3}));
    delete p;
}

TEST(shortestTie, "shortestJob: same number of blocks -> lower id first") {
    std::vector<GPU> gpus(1, GPU(4, 4));
    GenerativeRequest a(8, LLAMA, 0, "q w", "", 0), b(4, LLAMA, 5, "e r", "", 0);
    SchedulingPolicy* p = new ShortestJobPolicy();
    CHECK_EQ(p->choose(two(a, b), gpus), (Order{1, 0}));
    delete p;
}

TEST(shortestIgnoresCache, "shortestJob uses the MAX need (no cache): r5 (4 blocks) before r3 (5)") {
    std::vector<GPU> gpus(1, GPU(10, 4));   // nothing cached: same order as with cache
    SchedulingPolicy* p = new ShortestJobPolicy();
    CHECK_EQ(p->choose(two(R3, R5), gpus), (Order{1, 0}));
    delete p;
}

// ---------------- LongestPrefixPolicy ----------------

TEST(longestSpec, "longestPrefix, spec example -> {3, 2, 0, 1}") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p = new LongestPrefixPolicy();
    CHECK_EQ(p->choose(specExample(), gpus), (Order{3, 2, 0, 1}));
    delete p;
}

TEST(longestAnyGpu, "longestPrefix: h = the best over ALL GPUs") {
    std::vector<GPU> gpus;
    gpus.push_back(GPU(10, 4));      // GPU 0: nothing cached
    gpus.push_back(seededGpu());     // GPU 1: "the cat sat"
    SchedulingPolicy* p = new LongestPrefixPolicy();
    CHECK_EQ(p->choose(two(R3, R5), gpus), (Order{1, 0}));
    delete p;
}

TEST(longestTie, "longestPrefix: same h -> lower id first") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p = new LongestPrefixPolicy();
    CHECK_EQ(p->choose(two(R4, R3), gpus), (Order{1, 0}));   // both h = 0
    delete p;
}

// ---------------- all policies ----------------

TEST(emptyList, "no eligible requests -> empty order") {
    std::vector<GPU> gpus(1, GPU(4, 4));
    std::vector<const Request*> none;
    SchedulingPolicy* p1 = new ArrivalOrderPolicy();
    SchedulingPolicy* p2 = new ShortestJobPolicy();
    SchedulingPolicy* p3 = new LongestPrefixPolicy();
    CHECK(p1->choose(none, gpus).empty());
    CHECK(p2->choose(none, gpus).empty());
    CHECK(p3->choose(none, gpus).empty());
    delete p1; delete p2; delete p3;
}

TEST(noSideEffects, "choose() changes nothing in the GPUs") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p = new LongestPrefixPolicy();
    p->choose(specExample(), gpus);
    CHECK_EQ(gpus[0].availableSlots(), 10u);
    CHECK_EQ(gpus[0].findLongestCachedPrefix("llama", 4, Words{"the", "cat", "sat"}).matchedTokens, 3u);
    delete p;
}

TEST(clones, "clone() through a base pointer: same kind of policy, same order") {
    std::vector<GPU> gpus(1, seededGpu());
    SchedulingPolicy* p[3] = {new ArrivalOrderPolicy(), new ShortestJobPolicy(), new LongestPrefixPolicy()};
    for (int i = 0; i < 3; ++i) {
        STEP("clone policy " + std::to_string(i));
        SchedulingPolicy* c = p[i]->clone();
        CHECK(c != p[i]);
        CHECK_EQ(c->choose(specExample(), gpus), p[i]->choose(specExample(), gpus));
        delete c;
        delete p[i];
    }
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "SchedulingPolicy"); }
