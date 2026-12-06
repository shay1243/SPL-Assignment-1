// Unit tests for GPU (spec 4.4.3): slots, reservations, allocation, release,
// eviction, prefix cache, copy from another GPU, Rule of 5.
//
// The GPU can only create a block through a Request (double dispatch), so these tests
// also use the Request constructor and allocateOneBlock. Those are 2 short functions;
// everything else checked here is GPU code.
//
// DESIGN ASSUMPTIONS (our choices; change them here if you choose differently):
//   1. allocateBlock() gives the block to the request ALREADY ACQUIRED (refCount 1).
//      (our allocateOneBlock calls gpu.acquire.)
//   2. allocateBlock() uses one of the blocks the request reserved
//      (the GPU does reservedBlocks--). If you decide the Request calls unreserve()
//      itself, add `g.unreserve(1, r);` in newBlock() below.
#include "mini_test.h"
#include "GPU.h"
#include "Request.h"

static Model M("m", 2);   // embedding 2 + blockSize 4  ->  t = 2 tokens per block
static GenerativeRequest GEN(1, M, 0, "a b", "", 0);
static EmbeddingRequest EMB(2, M, 0, "a");

// Reserve one block for `r` and create it. Returns its slot.
static std::size_t newBlock(GPU& g, const Request& r) {
    g.reserve(1, r);
    return g.allocateBlock(r);
}

// A cached (idle) KV block with the key `tokens`, in the lowest free slot.
static std::size_t cachedBlock(GPU& g, const Words& tokens, int firstValue = 0) {
    std::size_t s = newBlock(g, GEN);
    g.writeToBlock(s, 0, firstValue);
    g.assignPrefixToBlock(s, tokens, "m");
    g.release(s);
    return s;
}

static std::vector<std::size_t> ids(std::size_t a) { return std::vector<std::size_t>(1, a); }
static std::vector<std::size_t> ids(std::size_t a, std::size_t b) {
    std::vector<std::size_t> v; v.push_back(a); v.push_back(b); return v;
}

// ---------------- basics ----------------

TEST(newGpu, "new GPU: every slot available; getBlockNum / getBlockSize") {
    GPU g(3, 4);
    CHECK_EQ(g.availableSlots(), 3u);
    CHECK_EQ(g.getBlockNum(), 3u);
    CHECK_EQ(g.getBlockSize(), 4u);
    CHECK(!g.isBlockActive(0));
}

TEST(blocksForMemory, "getBlocksForMemory rounds UP (blockSize 4)") {
    GPU g(3, 4);
    CHECK_EQ(g.getBlocksForMemory(0), 0u);
    CHECK_EQ(g.getBlocksForMemory(1), 1u);
    CHECK_EQ(g.getBlocksForMemory(4), 1u);
    CHECK_EQ(g.getBlocksForMemory(5), 2u);
    CHECK_EQ(g.getBlocksForMemory(8), 2u);
}

TEST(reserve, "reserve / unreserve change availableSlots") {
    GPU g(4, 4);
    g.reserve(3, GEN);
    CHECK_EQ(g.availableSlots(), 1u);
    g.unreserve(2, GEN);
    CHECK_EQ(g.availableSlots(), 3u);
}

TEST(allocateLowest, "allocateBlock takes the lowest empty slot; the block is active") {
    GPU g(3, 4);
    STEP("allocate 3 blocks");
    CHECK_EQ(newBlock(g, GEN), 0u);
    CHECK_EQ(newBlock(g, GEN), 1u);
    CHECK_EQ(newBlock(g, EMB), 2u);
    CHECK(g.isBlockActive(0));
    CHECK(g.isBlockActive(2));
}

TEST(allocateUsesReservation, "a created block comes OUT of the reservation (assumption 2)") {
    GPU g(4, 4);
    g.reserve(2, GEN);
    CHECK_EQ(g.availableSlots(), 2u);
    g.allocateBlock(GEN);   // reserved 1 + active 1
    CHECK_EQ(g.availableSlots(), 2u);
    g.allocateBlock(GEN);   // reserved 0 + active 2
    CHECK_EQ(g.availableSlots(), 2u);
}

TEST(zeroAndWrite, "a new block is all 0; writeToBlock / readFromBlock") {
    GPU g(2, 4);
    std::size_t s = newBlock(g, GEN);
    CHECK_EQ(g.readFromBlock(s, 3), 0);
    g.writeToBlock(s, 3, 42);
    CHECK_EQ(g.readFromBlock(s, 3), 42);
    CHECK_EQ(g.readFromBlock(s, 0), 0);
}

// ---------------- release ----------------

TEST(acquireTwice, "acquire twice + release once: still active") {
    GPU g(2, 4);
    std::size_t s = newBlock(g, GEN);   // refCount 1
    std::size_t before = g.availableSlots();
    g.acquire(s);                       // refCount 2
    CHECK_EQ(g.availableSlots(), before);   // still ONE active block
    g.release(s);                       // refCount 1
    CHECK(g.isBlockActive(s));
    CHECK_EQ(g.availableSlots(), before);
}

TEST(releaseKeyed, "KV block WITH a key: after the last release it stays cached (idle)") {
    GPU g(3, 4);
    std::size_t s = newBlock(g, GEN);
    g.writeToBlock(s, 0, 5);
    g.assignPrefixToBlock(s, Words{"a", "b"}, "m");
    std::size_t before = g.availableSlots();
    STEP("release the keyed block");
    g.release(s);
    CHECK(!g.isBlockActive(s));
    CHECK_EQ(g.availableSlots(), before + 1);   // idle blocks count as available
    PrefixMatch p = g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c"});
    CHECK_EQ(p.matchedTokens, 2u);
    CHECK_EQ(p.blockIds, ids(s));
    CHECK_EQ(g.readFromBlock(s, 0), 5); // data still there
}

TEST(releaseNoKey, "KV block WITHOUT a key: deleted on the last release (slot becomes empty)") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b"});        // slot 0: idle cached
    std::size_t s = newBlock(g, GEN);       // slot 1: no key
    g.release(s);
    STEP("allocate again");
    // slot 1 is EMPTY now -> it is used before evicting slot 0
    CHECK_EQ(newBlock(g, GEN), 1u);
}

TEST(releaseWorkspace, "EmbeddingWorkspace: deleted on the last release") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b"});        // slot 0: idle cached
    std::size_t s = newBlock(g, EMB);       // slot 1: workspace
    g.release(s);
    CHECK_EQ(newBlock(g, GEN), 1u);         // empty slot 1, no eviction of slot 0
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).matchedTokens, 2u);
}

// ---------------- eviction ----------------

TEST(emptyBeforeIdle, "an empty slot is used before evicting an idle block") {
    GPU g(3, 4);
    cachedBlock(g, Words{"a", "b"});
    CHECK_EQ(newBlock(g, GEN), 1u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).matchedTokens, 2u);
}

TEST(evictLowestIdle, "no empty slot: evict the LOWEST idle block, forget its key, new block is 0") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b"}, 7);     // slot 0
    cachedBlock(g, Words{"c", "d"}, 8);     // slot 1
    STEP("allocate in a full GPU");
    std::size_t s = newBlock(g, GEN);
    CHECK_EQ(s, 0u);
    CHECK_EQ(g.getEvictions(), 1u);
    CHECK_EQ(g.readFromBlock(s, 0), 0);     // a NEW block, not the old data
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).matchedTokens, 0u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"c", "d"}).matchedTokens, 2u);
}

TEST(evictSkipsActive, "eviction never takes an active block") {
    GPU g(2, 4);
    std::size_t held = newBlock(g, GEN);    // slot 0, active
    g.assignPrefixToBlock(held, Words{"a", "b"}, "m");
    cachedBlock(g, Words{"c", "d"});        // slot 1, idle
    CHECK_EQ(newBlock(g, GEN), 1u);
    CHECK(g.isBlockActive(0));
}

// ---------------- prefix keys ----------------

TEST(duplicateKey, "same model + key twice: the 2nd block gets NO key (deleted on release)") {
    GPU g(2, 4);
    std::size_t s0 = newBlock(g, GEN);
    std::size_t s1 = newBlock(g, GEN);
    g.assignPrefixToBlock(s0, Words{"a", "b"}, "m");
    g.assignPrefixToBlock(s1, Words{"a", "b"}, "m");   // duplicate
    g.release(s0);
    g.release(s1);   // no key -> deleted -> slot 1 empty
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).blockIds, ids(0));
    CHECK_EQ(newBlock(g, GEN), 1u);   // the empty slot, not an eviction of slot 0
}

TEST(otherModelNotDuplicate, "same key but another model is NOT a duplicate") {
    GPU g(2, 4);
    std::size_t s0 = newBlock(g, GEN);
    std::size_t s1 = newBlock(g, GEN);
    g.assignPrefixToBlock(s0, Words{"a", "b"}, "m");
    g.assignPrefixToBlock(s1, Words{"a", "b"}, "other");
    CHECK_EQ(g.findLongestCachedPrefix("other", 2, Words{"a", "b"}).blockIds, ids(1));
}

TEST(prefixChain, "findLongestCachedPrefix follows the chain block by block") {
    GPU g(4, 4);
    cachedBlock(g, Words{"a", "b"});             // slot 0
    cachedBlock(g, Words{"a", "b", "c", "d"});   // slot 1
    PrefixMatch p = g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d", "x"});
    CHECK_EQ(p.matchedTokens, 4u);
    CHECK_EQ(p.blockIds, ids(0, 1));
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c"}).matchedTokens, 2u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).matchedTokens, 2u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a"}).matchedTokens, 0u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"x", "y"}).matchedTokens, 0u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words()).matchedTokens, 0u);
}

TEST(prefixOtherModel, "a cached prefix of another model does not match") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b"});
    PrefixMatch p = g.findLongestCachedPrefix("other", 2, Words{"a", "b"});
    CHECK_EQ(p.matchedTokens, 0u);
    CHECK(p.blockIds.empty());
}

TEST(prefixChainBroken, "the chain stops at the first missing block") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b", "c", "d"});   // block 2 exists, block 1 ("a b") does not
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"}).matchedTokens, 0u);
}

TEST(prefixSlotOrder, "blockIds come in chain order, not slot order") {
    GPU g(2, 4);
    std::size_t s0 = newBlock(g, GEN);
    std::size_t s1 = newBlock(g, GEN);
    g.assignPrefixToBlock(s0, Words{"a", "b", "c", "d"}, "m");
    g.assignPrefixToBlock(s1, Words{"a", "b"}, "m");
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"}).blockIds, ids(1, 0));
}

TEST(prefixSeparator, "keys keep the word borders: {ab, c} is not {a, bc}") {
    GPU g(2, 4);
    cachedBlock(g, Words{"ab", "c"});
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "bc"}).matchedTokens, 0u);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"ab", "c"}).matchedTokens, 2u);
}

TEST(prefixExactKey, "a key must be EQUAL, not just contain the prefix") {
    GPU g(2, 4);
    cachedBlock(g, Words{"x", "a b"});   // a strange key that contains "a b" inside it
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).matchedTokens, 0u);
}

TEST(prefixTokensPerBlock, "tokens per block t = blockSize / embeddingSize") {
    GPU g(2, 4);
    cachedBlock(g, Words{"a", "b", "c", "d"});
    // embedding 1 -> t = 4: the block {a b c d} is block 1 of the chain
    PrefixMatch p = g.findLongestCachedPrefix("m", 1, Words{"a", "b", "c", "d", "e"});
    CHECK_EQ(p.matchedTokens, 4u);
    CHECK_EQ(p.blockIds, ids(0));
}

// ---------------- copy from another GPU ----------------

TEST(copyFromOther, "copyMemoryFromOtherGPU: same keys + data, copies are idle, source unchanged") {
    GPU src(3, 4);
    cachedBlock(src, Words{"a", "b"}, 111);
    cachedBlock(src, Words{"a", "b", "c", "d"}, 222);
    GPU dst(3, 4);
    STEP("dst.copyMemoryFromOtherGPU(src, {0, 1})");
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    PrefixMatch p = dst.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"});
    CHECK_EQ(p.matchedTokens, 4u);
    if (p.blockIds.size() == 2) {
        CHECK_EQ(dst.readFromBlock(p.blockIds[0], 0), 111);
        CHECK_EQ(dst.readFromBlock(p.blockIds[1], 0), 222);
        CHECK(!dst.isBlockActive(p.blockIds[0]));
        dst.writeToBlock(p.blockIds[0], 0, 5);   // deep copy
    }
    CHECK_EQ(dst.availableSlots(), 3u);
    CHECK_EQ(src.readFromBlock(0, 0), 111);
    CHECK_EQ(src.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"}).matchedTokens, 4u);
}

TEST(copyNoDuplicates, "copying keys the GPU already has adds nothing") {
    GPU src(2, 4);
    cachedBlock(src, Words{"a", "b"});
    cachedBlock(src, Words{"a", "b", "c", "d"});
    GPU dst(4, 4);
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    CHECK_EQ(newBlock(dst, GEN), 2u);   // slots 2, 3 are still empty
}

TEST(copyEvicts, "copy into a GPU full of idle blocks evicts them") {
    GPU src(2, 4);
    cachedBlock(src, Words{"a", "b"});
    cachedBlock(src, Words{"a", "b", "c", "d"});
    GPU dst(2, 4);
    cachedBlock(dst, Words{"x", "y"});
    cachedBlock(dst, Words{"z", "w"});
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    CHECK_EQ(dst.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"}).matchedTokens, 4u);
    CHECK_EQ(dst.findLongestCachedPrefix("m", 2, Words{"x", "y"}).matchedTokens, 0u);
    CHECK_EQ(dst.getEvictions(), 2u);       // a copy that evicts counts as an eviction
}

TEST(copyKeepsChain, "copy never evicts a block of the chain it is copying (even the lowest idle one)") {
    GPU src(2, 4);
    cachedBlock(src, Words{"a", "b"});
    cachedBlock(src, Words{"a", "b", "c", "d"});
    GPU dst(2, 4);
    cachedBlock(dst, Words{"a", "b"});      // slot 0: idle, part of the chain -> must stay
    cachedBlock(dst, Words{"x", "y"});      // slot 1: idle, not in the chain -> evicted
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    PrefixMatch p = dst.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"});
    CHECK_EQ(p.matchedTokens, 4u);
    CHECK_EQ(p.blockIds, ids(0, 1));
    CHECK_EQ(dst.getEvictions(), 1u);
    CHECK_EQ(dst.availableSlots(), 2u);     // both copies are idle
}

TEST(counters, "cache hits / evictions: start at 0, addCacheHits adds, a GPU copy keeps them") {
    GPU g(1, 4);
    CHECK_EQ(g.getCacheHits(), 0u);
    CHECK_EQ(g.getEvictions(), 0u);
    g.addCacheHits(2);
    cachedBlock(g, Words{"a", "b"});
    newBlock(g, GEN);                       // evicts "a b"
    CHECK_EQ(g.getCacheHits(), 2u);
    CHECK_EQ(g.getEvictions(), 1u);
    STEP("GPU c(g)");                       // a server copy must print the same summary line
    GPU c(g);
    CHECK_EQ(c.getCacheHits(), 2u);
    CHECK_EQ(c.getEvictions(), 1u);
    STEP("GPU d(2, 4); d = g");
    GPU d(2, 4);
    d = g;
    CHECK_EQ(d.getCacheHits(), 2u);
    CHECK_EQ(d.getEvictions(), 1u);
}

TEST(copyKeepsActive, "copy never evicts an active block") {
    GPU src(2, 4);
    cachedBlock(src, Words{"a", "b"});
    cachedBlock(src, Words{"a", "b", "c", "d"});
    GPU dst(3, 4);
    std::size_t held = newBlock(dst, GEN);   // slot 0: active
    dst.writeToBlock(held, 0, 9);
    cachedBlock(dst, Words{"x", "y"});       // slot 1: idle
    dst.copyMemoryFromOtherGPU(src, ids(0, 1));
    CHECK(dst.isBlockActive(0));
    CHECK_EQ(dst.readFromBlock(0, 0), 9);
    CHECK_EQ(dst.findLongestCachedPrefix("m", 2, Words{"a", "b", "c", "d"}).matchedTokens, 4u);
}

// ---------------- Rule of 5 ----------------
// A GPU in the middle of a run: slot 0 idle cached (111), slot 1 active (222), 1 more block reserved.
// The copy must have the SAME availableSlots as the original had (whatever that number is:
// if it is wrong in the original too, test allocateUsesReservation fails, not these).
static void fill(GPU& g) {
    cachedBlock(g, Words{"a", "b"}, 111);
    std::size_t s = newBlock(g, GEN);
    g.writeToBlock(s, 0, 222);
    g.reserve(1, GEN);
}
static void checkFilled(GPU& g, std::size_t expectedAvailable) {
    CHECK_EQ(g.getBlockNum(), 4u);
    CHECK_EQ(g.getBlockSize(), 4u);
    CHECK_EQ(g.availableSlots(), expectedAvailable);
    CHECK(!g.isBlockActive(0));
    CHECK(g.isBlockActive(1));
    CHECK_EQ(g.readFromBlock(0, 0), 111);
    CHECK_EQ(g.readFromBlock(1, 0), 222);
    CHECK_EQ(g.findLongestCachedPrefix("m", 2, Words{"a", "b"}).blockIds, ids(0));
}

TEST(filledState, "the mid-run GPU used below: available = 4 - 1 active - 1 reserved = 2") {
    GPU g(4, 4);
    fill(g);
    checkFilled(g, 2);
}

TEST(copyCtor, "copy constructor: same state (counts, reservations, keys), deep copy") {
    GPU g(4, 4);
    fill(g);
    std::size_t avail = g.availableSlots();
    STEP("GPU c(g)");
    GPU c(g);
    checkFilled(c, avail);
    c.writeToBlock(0, 0, 5);
    CHECK_EQ(g.readFromBlock(0, 0), 111);
    STEP("release slot 1 in the copy only");
    c.release(1);
    CHECK(g.isBlockActive(1));
    CHECK_EQ(g.availableSlots(), avail);   // the original did not change
}

TEST(copyAssign, "copy assignment: replaces the old blocks, same state, deep copy") {
    GPU g(4, 4);
    fill(g);
    GPU c(2, 8);
    newBlock(c, GEN);            // c has its own block: it must be freed (valgrind)
    std::size_t avail = g.availableSlots();
    STEP("c = g");
    c = g;
    checkFilled(c, avail);
    c.writeToBlock(1, 0, 5);
    CHECK_EQ(g.readFromBlock(1, 0), 222);
}

TEST(selfAssignGpu, "self-assignment g = g keeps everything") {
    GPU g(4, 4);
    fill(g);
    GPU& alias = g;
    std::size_t avail = g.availableSlots();
    STEP("g = g");
    g = alias;
    checkFilled(g, avail);
}

TEST(moveCtor, "move constructor: the new GPU has the blocks and the state") {
    GPU g(4, 4);
    fill(g);
    std::size_t avail = g.availableSlots();
    STEP("GPU m(std::move(g))");
    GPU m(std::move(g));
    checkFilled(m, avail);
    STEP("end of test: both destroyed (g must not delete m's blocks)");
}

TEST(moveAssign, "move assignment: frees the old blocks, takes the state") {
    GPU g(4, 4);
    fill(g);
    GPU m(2, 8);
    newBlock(m, GEN);
    std::size_t avail = g.availableSlots();
    STEP("m = std::move(g)");
    m = std::move(g);
    checkFilled(m, avail);
    STEP("end of test: both destroyed");
}

TEST(inVector, "a vector<GPU> can grow (copies/moves GPUs inside)") {
    GPU model(4, 4);
    fill(model);
    std::size_t avail = model.availableSlots();
    std::vector<GPU> v;
    for (int i = 0; i < 5; ++i) {
        v.push_back(GPU(4, 4));
        fill(v.back());
    }
    checkFilled(v[0], avail);
    checkFilled(v[4], avail);
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "GPU"); }
