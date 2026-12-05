#!/bin/bash
# Runs every test of the project. Run it from the project root:
#
#   tests/run_tests.sh            build + end-to-end tests
#   tests/run_tests.sh -v         same, plus valgrind on every end-to-end test (slower)
#   tests/run_tests.sh -u         same, plus the unit tests in tests/tests.cpp
#   tests/run_tests.sh -v -u      everything
#   tests/run_tests.sh 05         only the end-to-end tests whose name contains "05"
#
# End-to-end test = a config file tests/e2e/NAME.json + the output we expect,
# worked out by hand, in tests/e2e/NAME.expected. The hand traces are in tests/e2e/TRACES.md.

cd "$(dirname "$0")/.." || exit 1
ulimit -c 0   # a crashing program must not write a "core" dump file

VALGRIND=0
UNIT=0
FILTER=""
for arg in "$@"; do
    case "$arg" in
        -v) VALGRIND=1 ;;
        -u) UNIT=1 ;;
        *)  FILTER="$arg" ;;
    esac
done

RED='\033[31m'; GREEN='\033[32m'; YELLOW='\033[33m'; NC='\033[0m'
OUT=tests/out          # actual outputs are saved here, so you can look at them
mkdir -p "$OUT"

# ---------- 1. build ----------
echo "=== make"
make clean > /dev/null
BUILD_LOG=$(make 2>&1)
WARNINGS=$(echo "$BUILD_LOG" | grep -E "warning|error")
if [ ! -x bin/server ]; then
    echo -e "${RED}BUILD FAILED${NC}"
    echo "$WARNINGS"
    exit 1
fi
if [ -n "$WARNINGS" ]; then
    echo -e "${YELLOW}built, but with warnings (the spec says: zero warnings):${NC}"
    echo "$WARNINGS"
else
    echo -e "${GREEN}built with zero warnings${NC}"
fi

# ---------- 2. end-to-end tests ----------
echo "=== end-to-end tests (tests/e2e)"
pass=0; fail=0
for cfg in tests/e2e/*.json; do
    name=$(basename "$cfg" .json)
    [ -n "$FILTER" ] && [[ "$name" != *"$FILTER"* ]] && continue
    expected="tests/e2e/$name.expected"
    actual="$OUT/$name.actual"
    timeout 10 ./bin/server "$cfg" > "$actual" 2> "$OUT/$name.stderr"
    code=$?
    if [ $code -eq 0 ] && diff -q "$expected" "$actual" > /dev/null; then
        echo -e "${GREEN}PASS${NC} $name"
        pass=$((pass+1))
    else
        fail=$((fail+1))
        if [ $code -eq 124 ]; then echo -e "${RED}FAIL${NC} $name  (timeout: endless loop?)"
        elif [ $code -ne 0 ];  then echo -e "${RED}FAIL${NC} $name  (crashed, exit code $code)"
        else echo -e "${RED}FAIL${NC} $name"; fi
        # show expected vs actual side by side (first lines only)
        diff --label expected --label actual -u "$expected" "$actual" | head -20 | sed 's/^/      /'
    fi
    if [ $VALGRIND -eq 1 ]; then
        vlog="$OUT/$name.valgrind"
        timeout 60 valgrind --leak-check=full --show-reachable=yes ./bin/server "$cfg" > /dev/null 2> "$vlog"
        if grep -q "ERROR SUMMARY: 0 errors" "$vlog" && grep -q "All heap blocks were freed" "$vlog"; then
            echo -e "     ${GREEN}valgrind clean${NC}"
        else
            echo -e "     ${RED}valgrind problems${NC} -> see $vlog"
            grep -E "ERROR SUMMARY|definitely lost|indirectly lost|still reachable|Invalid" "$vlog" | head -5 | sed 's/^/      /'
        fi
    fi
done
echo "end-to-end: $pass passed, $fail failed"

# ---------- 3. unit tests (tests/tests.cpp, from Shay's commit ed8f829) ----------
if [ $UNIT -eq 1 ]; then
    echo "=== unit tests (tests/tests.cpp)"
    mkdir -p "$OUT/unit"
    for f in src/*.cpp; do
        [ "$(basename "$f")" = "Main.cpp" ] && continue
        g++ -g -std=c++11 -c -Iinclude "$f" -o "$OUT/unit/$(basename "$f" .cpp).o" || exit 1
    done
    g++ -g -std=c++11 -Iinclude tests/tests.cpp "$OUT"/unit/*.o -o "$OUT/unit/unit_tests" || exit 1
    # the [PASS]/[FAIL] lines go to stderr; keep only failures and the summary
    "$OUT/unit/unit_tests" 2>&1 | grep -vE "^\s*\[PASS\]"
fi
