#include <iostream>
#include "Model.h"

int main(){
    // FIX 1: In Java you write `Model m = new Model(...)`.
    // In C++, `new` gives you a POINTER (Model*), not an object. So the old line
    // tried to put a pointer into a Model, which does not compile.
    // To make an object on the stack, just call the constructor directly.
    // The object is destroyed automatically at the end of main (no GC, no delete).
    Model m("model1", 100);

    // `m` is an object, so we use the dot: m.tokenizer(...)  (not the arrow).
    std::vector<std::string> tokens = m.tokenizer("hello !!hi ,, ee");

    // FIX 2: `for (token in tokens)` is Python. Java uses `for (String t : list)`.
    // C++11 uses the Java shape (a colon), but you must write the type.
    // `const std::string&` means: look at each element, do not copy it, do not change it.
    for (const std::string& token : tokens){
        // FIX 3: print a separator, so you can see where each token starts and ends.
        // Here I wrap each token in [] so empty tokens are easy to spot.
        std::cout << "[" << token << "]" << std::endl;
    }
    return 0;
}
