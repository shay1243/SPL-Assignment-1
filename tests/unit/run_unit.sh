#!/bin/bash
# Per-class unit tests. Run from anywhere:
#
#   tests/unit/run_unit.sh                  all classes, bottom-up
#   tests/unit/run_unit.sh GPU Request      only these classes
#   tests/unit/run_unit.sh -v GPU           + valgrind on every GPU test (one run per test)
#
# Order = bottom-up (a class only uses the classes above it in this list):
#   MemoryBlock -> Model -> GPU -> Request -> SchedulingPolicy -> Server
# Fix failures from the TOP: a bug in GPU also breaks the Request and Server tests.
#
# Each src/X.cpp is compiled ALONE, with the exact flags of the Makefile, so a class that
# does not compile does not stop the tests of the other classes. Its functions are just
# missing: a test that calls them CRASHES (segmentation fault).
#
# One test, by itself (in gdb or valgrind):
#   tests/out/unit/test_GPU --list
#   tests/out/unit/test_GPU --only copyCtor
#   valgrind --leak-check=full tests/out/unit/test_GPU --only copyCtor

cd "$(dirname "$0")/../.." || exit 1
ulimit -c 0   # a crashing test must not write a "core" dump file

VALGRIND=0
CLASSES=()
for arg in "$@"; do
    case "$arg" in
        -v) VALGRIND=1 ;;
        *)  CLASSES+=("$arg") ;;
    esac
done
[ ${#CLASSES[@]} -eq 0 ] && CLASSES=(MemoryBlock Model GPU Request SchedulingPolicy Server)

RED='\033[31m'; GREEN='\033[32m'; YELLOW='\033[33m'; NC='\033[0m'
OUT=tests/out/unit
mkdir -p "$OUT/obj"
rm -f "$OUT"/obj/*.o

# ---------- 1. compile every class alone ----------
echo "=== compile each class (g++ -g -Wall -Weffc++ -std=c++11)"
for f in src/*.cpp; do
    name=$(basename "$f" .cpp)
    [ "$name" = "Main" ] && continue
    log=$(g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude "$f" -o "$OUT/obj/$name.o" 2>&1)
    if [ ! -f "$OUT/obj/$name.o" ]; then
        echo -e "  ${RED}DOES NOT COMPILE${NC} $name.cpp   (its tests will crash or fail to build)"
        echo "$log" | grep -E "error" | head -5 | sed 's/^/      /'
    elif echo "$log" | grep -q "warning"; then
        echo -e "  ${YELLOW}warnings${NC}  $name.cpp"
        echo "$log" | grep -E "warning" | sed 's/^/      /'
    else
        echo -e "  ${GREEN}ok${NC}        $name.cpp"
    fi
done

# ---------- 2. build and run each test program ----------
total_bad=0
for cls in "${CLASSES[@]}"; do
    src=tests/unit/test_$cls.cpp
    bin=$OUT/test_$cls
    if [ ! -f "$src" ]; then echo "no test file $src"; continue; fi
    echo
    # --unresolved-symbols=ignore-all: link even if a class did not compile (see the top).
    if ! g++ -g -std=c++11 -Wall -Iinclude -Itests/unit "$src" "$OUT"/obj/*.o -no-pie \
            -Wl,--unresolved-symbols=ignore-all -o "$bin" 2> "$OUT/test_$cls.build.log"; then
        echo -e "=== $cls\n  ${RED}TEST PROGRAM DOES NOT COMPILE${NC} (a header problem?) -> $OUT/test_$cls.build.log"
        grep -E "error" "$OUT/test_$cls.build.log" | head -8 | sed 's/^/      /'
        total_bad=$((total_bad+1))
        continue
    fi
    "$bin" || total_bad=$((total_bad+1))

    if [ $VALGRIND -eq 1 ]; then
        echo "  valgrind (one run per test):"
        "$bin" --list | while read -r id rest; do
            vlog="$OUT/valgrind_${cls}_$id.log"
            timeout 60 valgrind --leak-check=full --show-reachable=yes "$bin" --only "$id" > /dev/null 2> "$vlog"
            if grep -q "ERROR SUMMARY: 0 errors" "$vlog" && grep -q "All heap blocks were freed" "$vlog"; then
                echo -e "    ${GREEN}clean${NC}    $id"
            else
                echo -e "    ${RED}problems${NC} $id  -> $vlog"
                grep -E "ERROR SUMMARY|definitely lost|indirectly lost|Invalid|uninitialised" "$vlog" \
                    | head -4 | sed 's/^/        /'
            fi
        done
    fi
done

echo
if [ $total_bad -eq 0 ]; then echo -e "${GREEN}all classes pass${NC}"
else echo -e "${RED}$total_bad class(es) with failures${NC}  (fix from the top: MemoryBlock first)"; fi
