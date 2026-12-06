// Unit tests for Server (spec 4.1, 4.4.1): step(), serve() output, policy choice, Rule of 5.
// The Server uses every other class. Fix the other classes' tests first;
// then a failure here is most likely in Server.cpp.
//
// For big scenarios (prefix caching, eviction, multi-GPU) see the end-to-end tests in tests/e2e.
// Here: small configs, and the Rule of 5 tests compare a copied server with a fresh one.
#include <cstdio>
#include <fstream>

#include "mini_test.h"
#include "Server.h"

// Writes `json` to a temp file; deletes it at the end of the scope.
class TempConfig {
public:
    explicit TempConfig(const std::string& json) : path() {
        static int counter = 0;
        path = "/tmp/spl_unit_" + std::to_string(getpid()) + "_" + std::to_string(counter++) + ".json";
        std::ofstream out(path.c_str());
        out << json;
    }
    ~TempConfig() { std::remove(path.c_str()); }
    std::string path;
private:
    TempConfig(const TempConfig&);
    TempConfig& operator=(const TempConfig&);
};

// While it exists, everything printed to std::cout goes into a string.
class CaptureCout {
public:
    CaptureCout() : buffer(), old(std::cout.rdbuf(buffer.rdbuf())) {}
    ~CaptureCout() { std::cout.rdbuf(old); }
    std::string text() const { return buffer.str(); }
private:
    std::ostringstream buffer;
    std::streambuf* old;
    CaptureCout(const CaptureCout&);
    CaptureCout& operator=(const CaptureCout&);
};

static const std::string ZERO_SUMMARY = "summary: cycles=0 cache_hits=0 evictions=0\n";

static std::string serveAll(Server& s) {
    CaptureCout c;
    s.serve();
    return c.text();
}

// Builds a config. gpus = "16" or "4, 8" (memory_bytes of each GPU).
static std::string config(const std::string& policy, const std::string& gpus, const std::string& requests) {
    std::string g;
    std::string rest = gpus;
    while (!rest.empty()) {
        std::size_t comma = rest.find(',');
        std::string one = rest.substr(0, comma);
        if (!g.empty()) g += ", ";
        g += "{ \"memory_bytes\": " + one + " }";
        rest = (comma == std::string::npos) ? "" : rest.substr(comma + 1);
    }
    return "{ \"scheduling_policy\": \"" + policy + "\", \"block_size\": 4,"
           " \"gpus\": [" + g + "],"
           " \"models\": [ { \"id\": \"g\", \"embedding_size\": 2 }, { \"id\": \"e\", \"embedding_size\": 4 } ],"
           " \"requests\": [" + requests + "] }";
}
static std::string gen(int id, int cycle, const std::string& prompt, const std::string& out, int max) {
    return "{ \"id\": " + std::to_string(id) + ", \"type\": \"generative\", \"model\": \"g\", \"cycle\": " +
           std::to_string(cycle) + ", \"prompt\": \"" + prompt + "\", \"scripted_output\": \"" + out +
           "\", \"max_output_tokens\": " + std::to_string(max) + " }";
}
static std::string emb(int id, int cycle, const std::string& prompt) {
    return "{ \"id\": " + std::to_string(id) + ", \"type\": \"text_embedder\", \"model\": \"e\", \"cycle\": " +
           std::to_string(cycle) + ", \"prompt\": \"" + prompt + "\" }";
}

// ---------------- output ----------------

TEST(noRequests, "no requests: only the summary, cycles=0") {
    TempConfig cfg(config("arrivalOrder", "16", ""));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "summary: cycles=0 cache_hits=0 evictions=0\n");
}

TEST(stepFalse, "step() returns false when nothing is left") {
    TempConfig cfg(config("arrivalOrder", "16", ""));
    Server s(cfg.path);
    CaptureCout c;
    CHECK(!s.step());
    CHECK_EQ(c.text(), "");
}

TEST(oneRequest, "one generative request: the exact finished + summary lines") {
    TempConfig cfg(config("arrivalOrder", "16", gen(1, 0, "a b c", "x y", 2)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=4 gpu=0: x y\nsummary: cycles=5 cache_hits=0 evictions=0\n");
}

TEST(stepByStep, "step() runs ONE cycle: 5 steps return true, the 6th false") {
    TempConfig cfg(config("arrivalOrder", "16", gen(1, 0, "a b c", "x y", 2)));
    Server s(cfg.path);
    CaptureCout c;
    for (int i = 0; i < 4; ++i) CHECK(s.step());
    CHECK_EQ(c.text(), "");                       // not finished yet after 4 cycles
    CHECK(s.step());
    CHECK_EQ(c.text(), "finished 1 cycle=4 gpu=0: x y\n");
    CHECK(!s.step());
}

TEST(emptyOutput, "empty output: \"finished 1 cycle=0 gpu=0: \" (space after the colon)") {
    TempConfig cfg(config("arrivalOrder", "16", gen(1, 0, "a", "", 0)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=0 gpu=0: \nsummary: cycles=1 cache_hits=0 evictions=0\n");
}

TEST(laterCycle, "a request that arrives at cycle 2 starts at cycle 2") {
    TempConfig cfg(config("arrivalOrder", "16", gen(1, 2, "a", "", 0)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=2 gpu=0: \nsummary: cycles=3 cache_hits=0 evictions=0\n");
}

TEST(rejected, "a request bigger than every GPU is rejected on arrival (blocks, not ints!)") {
    // "a b c d" + 1 = 5 tokens * 2 = 10 ints = 3 blocks > 1 slot
    TempConfig cfg(config("arrivalOrder", "4", gen(1, 0, "a b c d", "z", 1)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "rejected 1 cycle=0\nsummary: cycles=1 cache_hits=0 evictions=0\n");
}

TEST(notRejected, "a request that fits exactly is NOT rejected") {
    // "a b c" + 1 = 4 tokens = 8 ints = 2 blocks = 2 slots
    TempConfig cfg(config("arrivalOrder", "8", gen(1, 0, "a b c", "z", 1)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=3 gpu=0: z\nsummary: cycles=4 cache_hits=0 evictions=0\n");
}

TEST(chooseGpu, "the request goes to a GPU where it fits (gpu=1)") {
    TempConfig cfg(config("arrivalOrder", "4, 8", gen(1, 0, "a b", "c", 1)));   // 2 blocks
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=2 gpu=1: c\nsummary: cycles=3 cache_hits=0 evictions=0\n");
}

TEST(embedding, "embedding request output \"[347, -703, 613, -301]\"") {
    TempConfig cfg(config("arrivalOrder", "16", emb(1, 0, "hi")));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=0 gpu=0: [347, -703, 613, -301]\n"
                          "summary: cycles=1 cache_hits=0 evictions=0\n");
}

TEST(cacheHit, "a cached prefix counts as cache_hits=1") {
    TempConfig cfg(config("arrivalOrder", "16", gen(1, 0, "a b c", "", 0) + ", " + gen(2, 3, "a b c", "x y", 2)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=2 gpu=0: \nfinished 2 cycle=5 gpu=0: x y\n"
                          "summary: cycles=6 cache_hits=1 evictions=0\n");
}

TEST(eviction, "an evicted idle block counts as evictions=1") {
    // GPU with 2 slots. R1 leaves [a b] and [a b c d] idle; R2 needs a block -> evicts slot 0.
    TempConfig cfg(config("arrivalOrder", "8", gen(1, 0, "a b c d", "", 0) + ", " + gen(2, 4, "e f", "", 0)));
    Server s(cfg.path);
    CHECK_EQ(serveAll(s), "finished 1 cycle=3 gpu=0: \nfinished 2 cycle=5 gpu=0: \n"
                          "summary: cycles=6 cache_hits=0 evictions=1\n");
}

// R1 needs 4 blocks (7 tokens), R2 needs 2. The GPU has 4 slots, so only one can run first.
static std::string policyConfig(const std::string& policy) {
    return config(policy, "16", gen(1, 0, "a b c d e f", "z", 1) + ", " + gen(2, 0, "p q", "r", 1));
}
static std::string firstLine(const std::string& text) { return text.substr(0, text.find('\n')); }

TEST(policyArrival, "\"arrivalOrder\" in the config: R1 (lower id) runs first") {
    TempConfig cfg(policyConfig("arrivalOrder"));
    Server s(cfg.path);
    CHECK_EQ(firstLine(serveAll(s)), "finished 1 cycle=6 gpu=0: z");
}

TEST(policyShortest, "\"shortestJob\" in the config: R2 (2 blocks) runs first") {
    TempConfig cfg(policyConfig("shortestJob"));
    Server s(cfg.path);
    CHECK_EQ(firstLine(serveAll(s)), "finished 2 cycle=2 gpu=0: r");
}

// ---------------- Rule of 5 (copy / move in the MIDDLE of a run) ----------------
// The copy must print exactly what the original would print from that point on.

static std::string midRunConfig() {
    return config("arrivalOrder", "16",
                  gen(1, 0, "a b c", "x y", 2) + ", " + gen(2, 1, "a b d", "w", 1) + ", " +
                  emb(3, 2, "hi") + ", " + gen(4, 6, "late", "", 0));
}
// What a fresh server prints after its first 3 steps.
static std::string expectedTail(const std::string& path) {
    Server s(path);
    {
        CaptureCout ignore;
        s.step(); s.step(); s.step();
    }
    return serveAll(s);
}
static void threeSteps(Server& s) {
    CaptureCout ignore;
    s.step(); s.step(); s.step();
}

TEST(copyCtor, "copy constructor mid-run: the copy goes on alone, even after the original is deleted") {
    TempConfig cfg(midRunConfig());
    std::string tail = expectedTail(cfg.path);
    CHECK(tail.find("finished 4") != std::string::npos);
    Server* original = new Server(cfg.path);
    threeSteps(*original);
    STEP("Server copy(*original)");
    Server copy(*original);
    STEP("serve the original, then delete it");
    CHECK_EQ(serveAll(*original), tail);
    delete original;                              // a shallow copy would now hold dangling pointers
    STEP("serve the copy");
    CHECK_EQ(serveAll(copy), tail);
}

TEST(copyAssign, "copy assignment mid-run: old content freed, copy goes on alone") {
    TempConfig cfg(midRunConfig());
    TempConfig other(config("shortestJob", "8", gen(9, 0, "q", "", 0)));
    std::string tail = expectedTail(cfg.path);
    Server* original = new Server(cfg.path);
    threeSteps(*original);
    Server target(other.path);
    STEP("target = *original");
    target = *original;
    delete original;
    STEP("serve the target");
    CHECK_EQ(serveAll(target), tail);
}

TEST(selfAssign, "self-assignment s = s mid-run changes nothing") {
    TempConfig cfg(midRunConfig());
    std::string tail = expectedTail(cfg.path);
    Server s(cfg.path);
    threeSteps(s);
    Server& alias = s;
    STEP("s = s");
    s = alias;
    CHECK_EQ(serveAll(s), tail);
}

TEST(moveCtor, "move constructor mid-run: the new server goes on; the old one is empty") {
    TempConfig cfg(midRunConfig());
    std::string tail = expectedTail(cfg.path);
    Server s(cfg.path);
    threeSteps(s);
    STEP("Server m(std::move(s))");
    Server m(std::move(s));
    CHECK_EQ(serveAll(m), tail);
    STEP("step() and serve() on the moved-from server");
    {
        CaptureCout c;
        CHECK(!s.step());
    }
    CHECK_EQ(serveAll(s), ZERO_SUMMARY);            // spec 4.4.1: no GPUs/requests/policy, cycle 0
}

TEST(moveAssign, "move assignment mid-run: old content freed, the target goes on") {
    TempConfig cfg(midRunConfig());
    TempConfig other(config("shortestJob", "8", gen(9, 0, "q", "", 0)));
    std::string tail = expectedTail(cfg.path);
    Server s(cfg.path);
    threeSteps(s);
    Server target(other.path);
    STEP("target = std::move(s)");
    target = std::move(s);
    CHECK_EQ(serveAll(target), tail);
    STEP("step() and serve() on the moved-from server");
    {
        CaptureCout c;
        CHECK(!s.step());
    }
    CHECK_EQ(serveAll(s), ZERO_SUMMARY);
}

// ---------- copy / move after EVERY step k (config = tests/e2e/25_mid_run_mix.json) ----------
// At different k there are: an active embedding, reservations on both GPUs, a cross-GPU copy,
// waiting and pending requests. Each test stops at the first k that fails (see the last STEP).

static std::string mixConfig() {
    return config("longestPrefix", "16, 16",
                  gen(1, 0, "a b c", "x y", 2) + ", " + gen(2, 1, "a b d", "w", 1) + ", " +
                  emb(3, 1, "hello big world") + ", " + gen(4, 2, "p q r s t", "u v", 2) + ", " +
                  gen(5, 6, "a b c x y z", "k", 1) + ", " + gen(6, 9, "late", "", 0));
}
static const int MIX_CYCLES = 12;   // its summary says cycles=12
static void steps(Server& s, int k) {
    CaptureCout ignore;
    for (int i = 0; i < k; ++i) s.step();
}
// What a fresh server prints after its first k steps.
static std::string tailAfter(const std::string& path, int k) {
    Server s(path);
    steps(s, k);
    return serveAll(s);
}

TEST(copyEveryStep, "copy constructor after every step k = 0..12: the copy prints what the original prints") {
    TempConfig cfg(mixConfig());
    for (int k = 0; k <= MIX_CYCLES; ++k) {
        STEP("k = " + std::to_string(k) + ": copy, serve the original, delete it, serve the copy");
        std::string tail = tailAfter(cfg.path, k);
        Server* original = new Server(cfg.path);
        steps(*original, k);
        Server copy(*original);
        std::string a = serveAll(*original);
        delete original;
        std::string b = serveAll(copy);
        if (a != tail || b != tail) { CHECK_EQ(a, tail); CHECK_EQ(b, tail); return; }
    }
}

TEST(copyAssignEveryStep, "copy assignment (into a server that is itself mid-run) after every step k") {
    TempConfig cfg(mixConfig());
    TempConfig other(midRunConfig());
    for (int k = 0; k <= MIX_CYCLES; ++k) {
        STEP("k = " + std::to_string(k) + ": target = *original, delete original, serve target");
        std::string tail = tailAfter(cfg.path, k);
        Server* original = new Server(cfg.path);
        steps(*original, k);
        Server target(other.path);
        steps(target, 3);                         // the old content is mid-run too: must be freed
        target = *original;
        delete original;
        std::string b = serveAll(target);
        if (b != tail) { CHECK_EQ(b, tail); return; }
    }
}

TEST(moveEveryStep, "move constructor and move assignment after every step k") {
    TempConfig cfg(mixConfig());
    TempConfig other(midRunConfig());
    for (int k = 0; k <= MIX_CYCLES; ++k) {
        STEP("k = " + std::to_string(k) + ": Server m(std::move(s)), then target = std::move(m)");
        std::string tail = tailAfter(cfg.path, k);
        Server s(cfg.path);
        steps(s, k);
        Server m(std::move(s));
        Server target(other.path);
        steps(target, 3);
        target = std::move(m);
        std::string got = serveAll(target);
        std::string emptyS = serveAll(s);
        std::string emptyM = serveAll(m);
        if (got != tail || emptyS != ZERO_SUMMARY || emptyM != ZERO_SUMMARY) {
            CHECK_EQ(got, tail); CHECK_EQ(emptyS, ZERO_SUMMARY); CHECK_EQ(emptyM, ZERO_SUMMARY); return;
        }
    }
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "Server"); }
