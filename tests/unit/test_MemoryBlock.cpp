// Unit tests for MemoryBlock, KVBlock, EmbeddingWorkspace (spec 4.4.4).
// Uses ONLY MemoryBlock.cpp: if a test here fails, the bug is in MemoryBlock.
// Run with valgrind too (tests/unit/run_unit.sh -v MemoryBlock): leaks and double frees
// in the Rule of 5 only show up there.
#include <type_traits>
#include <utility>

#include "mini_test.h"
#include "MemoryBlock.h"

// So CHECK_EQ can print an IdleAction.
std::ostream& operator<<(std::ostream& out, IdleAction a) {
    if (a == IdleAction::KeepCached) return out << "KeepCached";
    if (a == IdleAction::Destroy) return out << "Destroy";
    return out << "Active";
}

// `KVBlock a(2); a = b;` must compile (the graders' tests do it).
// If KVBlock has no usable operator=, the test file would not compile at all,
// so the assignment goes through this helper: it assigns only if C++ allows it.
template <class T>
void assignIfPossible(T& to, const T& from, std::true_type) { to = from; }
template <class T>
void assignIfPossible(T&, const T&, std::false_type) {}
template <class T>
void moveAssignIfPossible(T& to, T& from, std::true_type) { to = std::move(from); }
template <class T>
void moveAssignIfPossible(T&, T&, std::false_type) {}

// ---------------- basics ----------------

TEST(newBlockIsZero, "a new block has `size` ints, all 0") {
    KVBlock kv(4);
    EmbeddingWorkspace ew(3);
    for (std::size_t i = 0; i < 4; ++i) CHECK_EQ(kv.readFromBlock(i), 0);
    for (std::size_t i = 0; i < 3; ++i) CHECK_EQ(ew.readFromBlock(i), 0);
}

TEST(writeRead, "writeToBlock then readFromBlock gives the value back") {
    KVBlock kv(4);
    kv.writeToBlock(0, 11);
    kv.writeToBlock(3, -7);
    CHECK_EQ(kv.readFromBlock(0), 11);
    CHECK_EQ(kv.readFromBlock(1), 0);
    CHECK_EQ(kv.readFromBlock(3), -7);
}

TEST(refCount, "acquire / release change refCount; a new block is idle") {
    KVBlock kv(2);
    CHECK_EQ(kv.getRefCount(), 0);
    CHECK(kv.isIdle());
    kv.acquire();
    kv.acquire();
    CHECK_EQ(kv.getRefCount(), 2);
    CHECK(!kv.isIdle());
    CHECK_EQ(kv.release(), IdleAction::Active);   // 2 -> 1: someone still holds it
    CHECK_EQ(kv.getRefCount(), 1);
}

TEST(lastReleaseKV, "KVBlock: last release says KeepCached") {
    KVBlock kv(2);
    kv.acquire();
    CHECK_EQ(kv.release(), IdleAction::KeepCached);
    CHECK(kv.isIdle());
}

TEST(lastReleaseEW, "EmbeddingWorkspace: last release says Destroy") {
    EmbeddingWorkspace ew(2);
    ew.acquire();
    CHECK_EQ(ew.release(), IdleAction::Destroy);
}

// ---------------- Rule of 5 ----------------

TEST(copyCtor, "copy constructor: same values, its OWN array, refCount 0") {
    KVBlock a(3);
    a.writeToBlock(0, 5);
    a.writeToBlock(2, 9);
    a.acquire();
    STEP("KVBlock b(a)");
    KVBlock b(a);
    CHECK_EQ(b.readFromBlock(0), 5);
    CHECK_EQ(b.readFromBlock(2), 9);
    CHECK_EQ(b.getRefCount(), 0);                // nobody holds the new copy yet
    STEP("write into the copy");
    b.writeToBlock(0, 100);
    CHECK_EQ(a.readFromBlock(0), 5);             // deep copy: the original did not change
}

TEST(copyAssignBase, "copy assignment (MemoryBlock::operator=): deep copy, other size, refCount 0") {
    KVBlock a(4);
    a.writeToBlock(3, 42);
    a.acquire();
    KVBlock b(2);
    b.writeToBlock(0, -1);
    MemoryBlock& baseB = b;                      // call the BASE operator= directly
    STEP("baseB = a");
    baseB = a;
    CHECK_EQ(b.readFromBlock(3), 42);            // b grew from 2 to 4 ints
    CHECK_EQ(b.getRefCount(), 0);
    b.writeToBlock(3, 1);
    CHECK_EQ(a.readFromBlock(3), 42);
}

TEST(copyAssignDerived, "KVBlock / EmbeddingWorkspace `a = b;` compiles and deep-copies") {
    CHECK(std::is_copy_assignable<KVBlock>::value);
    CHECK(std::is_copy_assignable<EmbeddingWorkspace>::value);
    KVBlock a(2), b(2);
    b.writeToBlock(1, 8);
    STEP("a = b (KVBlock)");
    assignIfPossible(a, b, std::is_copy_assignable<KVBlock>());
    CHECK_EQ(a.readFromBlock(1), 8);
    EmbeddingWorkspace c(2), d(2);
    d.writeToBlock(1, 6);
    STEP("c = d (EmbeddingWorkspace)");
    assignIfPossible(c, d, std::is_copy_assignable<EmbeddingWorkspace>());
    CHECK_EQ(c.readFromBlock(1), 6);
}

TEST(selfAssign, "self-assignment a = a keeps the data") {
    KVBlock a(2);
    a.writeToBlock(1, 77);
    MemoryBlock& alias = a;
    STEP("a = a");
    alias = a;
    CHECK_EQ(a.readFromBlock(1), 77);
}

TEST(moveCtor, "move constructor: takes the values; the old block can still be destroyed") {
    KVBlock a(3);
    a.writeToBlock(2, 31);
    STEP("KVBlock b(std::move(a))");
    KVBlock b(std::move(a));
    CHECK_EQ(b.readFromBlock(2), 31);
    STEP("end of test: a and b are destroyed (a must not free b's array)");
}

TEST(moveAssign, "move assignment: takes the values, frees the old array") {
    KVBlock a(3);
    a.writeToBlock(2, 13);
    KVBlock b(1);
    MemoryBlock& baseB = b;
    STEP("baseB = std::move(a)");
    baseB = std::move(a);
    CHECK_EQ(b.readFromBlock(2), 13);
    KVBlock c(3), d(1);
    c.writeToBlock(0, 4);
    STEP("d = std::move(c) (KVBlock)");
    CHECK(std::is_move_assignable<KVBlock>::value);
    moveAssignIfPossible(d, c, std::is_move_assignable<KVBlock>());
    CHECK_EQ(d.readFromBlock(0), 4);
    STEP("end of test: everything is destroyed");
}

TEST(cloneKV, "clone() of a KVBlock: same type (KeepCached), deep copy") {
    KVBlock a(2);
    a.writeToBlock(0, 3);
    const MemoryBlock& base = a;
    STEP("base.clone()");
    MemoryBlock* c = base.clone();
    CHECK_EQ(c->readFromBlock(0), 3);
    CHECK_EQ(c->onLastRelease(), IdleAction::KeepCached);
    c->writeToBlock(0, 50);
    CHECK_EQ(a.readFromBlock(0), 3);
    STEP("delete through MemoryBlock* (needs the virtual destructor)");
    delete c;
}

TEST(cloneEW, "clone() of an EmbeddingWorkspace: same type (Destroy), deep copy") {
    EmbeddingWorkspace a(2);
    a.writeToBlock(1, -2);
    const MemoryBlock& base = a;
    MemoryBlock* c = base.clone();
    CHECK_EQ(c->readFromBlock(1), -2);
    CHECK_EQ(c->onLastRelease(), IdleAction::Destroy);
    delete c;
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "MemoryBlock"); }
