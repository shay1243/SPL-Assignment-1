// mini_test.h - a very small test framework for the per-class unit tests.
//
// How a test file looks:
//
//     #include "mini_test.h"
//     TEST(newBlockIsZero, "a new block is all zeros") {
//         KVBlock b(4);
//         CHECK_EQ(b.readFromBlock(0), 0);
//     }
//     int main(int argc, char** argv) { return mt::runAll(argc, argv, "MemoryBlock"); }
//
// Why each test runs in its own child process (fork):
//   In C++ a bug often CRASHES the program (bad pointer, double free...).
//   If all tests ran in one process, the first crash would hide every later test.
//   Here a crash only kills that one test. The runner prints "CRASH" + the last STEP reached.
//
// Command line of every test program:
//   ./test_X                 run all tests (each in a child process)
//   ./test_X --list          print the test names
//   ./test_X --only NAME     run ONE test in this process (no fork). Use it with gdb / valgrind.
//
// Not part of the submission: test code may use POSIX (fork, pipe) and does not need -Weffc++.
#ifndef MINI_TEST_H_
#define MINI_TEST_H_

#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace mt {

// ---------- the list of tests ----------
struct TestCase {
    std::string id;      // short name, used with --only
    std::string title;   // what the test checks, in words
    void (*fn)();
    std::string file;    // where the test is written (to print its code on failure)
    int line;
};

inline std::vector<TestCase>& allTests() {
    static std::vector<TestCase> tests;
    return tests;
}

// A global object of this type is created by the TEST macro; its constructor adds the test.
struct Register {
    Register(const char* id, const char* title, void (*fn)(), const char* file, int line) {
        allTests().push_back(TestCase{id, title, fn, file, line});
    }
};

// ---------- state of the test that is running ----------
inline int& failures() {
    static int n = 0;
    return n;
}

// What the running test did so far. It lives in memory SHARED with the parent process,
// so after a crash the parent can still read it.
struct Shared {
    char step[512];      // the last STEP text
    int lastLine;        // the last CHECK / STEP line that was started
    int failCount;
    int failLines[64];   // the lines of the CHECKs that failed
};
inline Shared& shared() {
    static Shared* s = nullptr;
    if (s == nullptr) {
        void* p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        s = static_cast<Shared*>(p);
        s->step[0] = '\0';
        s->lastLine = 0;
        s->failCount = 0;
    }
    return *s;
}
inline char* stepBuffer() { return shared().step; }
inline void resetShared() { shared().lastLine = 0; shared().failCount = 0; }
inline void reached(int line) { shared().lastLine = line; }
inline void recordFail(int line) {
    if (shared().failCount < 64) shared().failLines[shared().failCount++] = line;
}

inline void step(const std::string& text) {
    std::strncpy(stepBuffer(), text.c_str(), 511);
    stepBuffer()[511] = '\0';
}

// ---------- printing values in failure messages ----------
template <class T>
std::string show(const T& value) {
    std::ostringstream out;
    out << value;
    return out.str();
}
inline std::string show(const std::string& s) { return "\"" + s + "\""; }
inline std::string show(const char* s) { return show(std::string(s)); }
inline std::string show(bool b) { return b ? "true" : "false"; }
template <class T>
std::string show(const std::vector<T>& v) {
    std::string out = "{";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += ", ";
        out += show(v[i]);
    }
    return out + "}";
}

template <class A, class B>
void checkEq(const A& actual, const B& expected, const char* expr, const char* file, int line) {
    if (!(actual == expected)) {
        failures()++;
        recordFail(line);
        std::cout << "      FAIL " << file << ":" << line << "   " << expr << "\n"
                  << "        expected: " << show(expected) << "\n"
                  << "        actual:   " << show(actual) << std::endl;
    }
}

inline void checkTrue(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        failures()++;
        recordFail(line);
        std::cout << "      FAIL " << file << ":" << line << "   expected true: " << expr << std::endl;
    }
}

inline std::string describeSignal(int sig) {
    switch (sig) {
        case SIGSEGV: return "segmentation fault: a bad pointer (nullptr / deleted memory / not linked function) or an index out of range";
        case SIGABRT: return "abort: double free, corrupted heap, a failed assertion (vector index out of range), or an uncaught exception";
        case SIGALRM: return "timeout (5 s): endless loop?";
        case SIGFPE:  return "arithmetic error: division by zero?";
        default:      return std::string("signal ") + strsignal(sig);
    }
}

// Prints the test's own code = the case (input) that was running.
//   FAIL >  this CHECK failed
//   CRASH>  the crash happened in this line, or after it and before the next CHECK / STEP
inline void printCase(const TestCase& t, bool crashed) {
    std::ifstream in(t.file.c_str());
    if (!in) { std::cout << "        (case: cannot open " << t.file << ")\n"; return; }
    std::cout << "        case:\n";
    std::string text;
    int n = 0;
    while (std::getline(in, text)) {
        ++n;
        if (n < t.line) continue;
        std::string mark = "      ";
        for (int i = 0; i < shared().failCount && i < 64; ++i)
            if (shared().failLines[i] == n) mark = "FAIL> ";
        if (crashed && n == shared().lastLine) mark = "CRASH>";
        std::cout << "        " << mark << " " << n << " | " << text << "\n";
        if (n > t.line && text.compare(0, 1, "}") == 0) break;   // end of the test body
    }
    if (crashed && shared().lastLine == 0)
        std::cout << "        CRASH> before the first CHECK / STEP (in the setup lines)\n";
}

// Runs one test in a child process. Returns 0 = pass, 1 = fail, 2 = crash.
inline int runInChild(const TestCase& t, std::string& output, std::string& crashText) {
    int fds[2];
    if (pipe(fds) != 0) { perror("pipe"); std::exit(3); }
    step("(test started, no STEP yet)");
    resetShared();
    std::cout.flush();
    pid_t pid = fork();
    if (pid == 0) {                       // ---- child ----
        close(fds[0]);
        dup2(fds[1], 1);                  // stdout -> pipe
        dup2(fds[1], 2);                  // stderr -> pipe (glibc "double free" messages)
        close(fds[1]);
        alarm(5);
        t.fn();                           // all locals of the test are destroyed here
        std::cout.flush();
        std::exit(failures() > 0 ? 1 : 0);
    }
    close(fds[1]);                        // ---- parent ----
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) output.append(buf, n);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        crashText = describeSignal(WTERMSIG(status)) + "\n        last STEP reached: " + stepBuffer();
        return 2;
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
}

inline int runAll(int argc, char** argv, const char* className) {
    std::vector<TestCase>& tests = allTests();
    if (argc >= 2 && std::string(argv[1]) == "--list") {
        for (std::size_t i = 0; i < tests.size(); ++i)
            std::cout << tests[i].id << "   " << tests[i].title << "\n";
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "--only") {
        for (std::size_t i = 0; i < tests.size(); ++i) {
            if (tests[i].id == argv[2]) {
                std::cout << "running " << tests[i].id << " (" << tests[i].title << ")" << std::endl;
                resetShared();
                tests[i].fn();
                if (failures() > 0) printCase(tests[i], false);
                std::cout << (failures() == 0 ? "PASS" : "FAIL") << std::endl;
                return failures() == 0 ? 0 : 1;
            }
        }
        std::cout << "no test named " << argv[2] << " (use --list)\n";
        return 3;
    }

    const char* GREEN = "\033[32m"; const char* RED = "\033[31m"; const char* NC = "\033[0m";
    int pass = 0, fail = 0, crash = 0;
    std::cout << "=== " << className << std::endl;
    for (std::size_t i = 0; i < tests.size(); ++i) {
        std::string output, crashText;
        int r = runInChild(tests[i], output, crashText);
        if (r == 0) {
            pass++;
            std::cout << "  " << GREEN << "PASS " << NC << tests[i].title << std::endl;
        } else {
            if (r == 1) { fail++;  std::cout << "  " << RED << "FAIL " << NC; }
            else        { crash++; std::cout << "  " << RED << "CRASH" << NC << " "; }
            std::cout << tests[i].title << "   [--only " << tests[i].id << "]" << std::endl;
            // indent the lines the test printed itself (e.g. glibc / assertion messages)
            std::istringstream lines(output);
            std::string line;
            while (std::getline(lines, line))
                std::cout << (line.compare(0, 6, "      ") == 0 ? "" : "        ") << line << "\n";
            if (r == 2) std::cout << "        " << crashText << std::endl;
            printCase(tests[i], r == 2);
        }
    }
    std::cout << "  -> " << className << ": " << pass << " passed, " << fail << " failed, "
              << crash << " crashed" << std::endl;
    return (fail + crash) == 0 ? 0 : 1;
}

}  // namespace mt

// TEST(id, "title") { ...body... }
#define TEST(id, title)                                  \
    static void id();                                    \
    static mt::Register register_##id(#id, title, id, __FILE__, __LINE__); \
    static void id()

// CHECK_EQ(actual, expected): on mismatch, prints both values. The test goes on.
// Write unsigned numbers with a `u` (3u) when the actual value is a size_t.
// If `expected` has commas in braces, wrap it in parentheses: CHECK_EQ(v, (Words{"a", "b"})).
#define CHECK_EQ(actual, expected) \
    (mt::reached(__LINE__), mt::checkEq((actual), (expected), #actual, __FILE__, __LINE__))
#define CHECK(cond) (mt::reached(__LINE__), mt::checkTrue((cond), #cond, __FILE__, __LINE__))

// STEP("text"): names what the test is about to do. If the test crashes, this text is shown.
#define STEP(text) (mt::reached(__LINE__), mt::step(text))

typedef std::vector<std::string> Words;

#endif
