// Unit tests for Model (spec 4.4.2): getters, tokenizer, clone.
// generateTokenEmbedding is supplied by the course, so it is not tested here
// (tests/tools/embed_ref is a copy of it, used by the Request tests).
#include "mini_test.h"
#include "Model.h"

TEST(getters, "getModelId / getEmbeddingSize return the constructor values") {
    Model m("llama", 8);
    CHECK_EQ(m.getModelId(), "llama");
    CHECK_EQ(m.getEmbeddingSize(), 8u);
}

TEST(simpleWords, "\"the cat sat\" -> {the, cat, sat} (the LAST word too)") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("the cat sat"), (Words{"the", "cat", "sat"}));
}

TEST(oneWord, "one word, no spaces -> {word}") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("hello"), (Words{"hello"}));
}

TEST(punctuation, "punctuation is removed: \"Hello, world!\" -> {Hello, world}") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("Hello, world!"), (Words{"Hello", "world"}));
    CHECK_EQ(m.tokenizer("a-b_c? 12x"), (Words{"abc", "12x"}));
}

TEST(manySpaces, "double / leading / trailing spaces give no empty tokens") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("a  b"), (Words{"a", "b"}));
    CHECK_EQ(m.tokenizer(" a b"), (Words{"a", "b"}));
    CHECK_EQ(m.tokenizer("a b "), (Words{"a", "b"}));
}

TEST(emptyWords, "a word that is only punctuation disappears: \"a !! b\" -> {a, b}") {
    // Our decision (progress.md): drop empty tokens. Check the forum.
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("a !! b"), (Words{"a", "b"}));
    CHECK_EQ(m.tokenizer("a !!"), (Words{"a"}));
}

TEST(emptyText, "empty text / only punctuation -> no tokens") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer(""), Words());
    CHECK_EQ(m.tokenizer("?! ,"), Words());
}

TEST(nonAscii, "non-ASCII bytes (é) do not crash and are removed") {
    Model m("m", 2);
    CHECK_EQ(m.tokenizer("caf\xC3\xA9 ok"), (Words{"caf", "ok"}));
}

TEST(constTokenizer, "tokenizer does not change the text it was given") {
    Model m("m", 2);
    std::string text = "x, y";
    m.tokenizer(text);
    CHECK_EQ(text, "x, y");
}

TEST(cloneModel, "clone(): a new heap Model with the same id and size") {
    Model m("e5", 4);
    STEP("m.clone()");
    Model* c = m.clone();
    CHECK(c != &m);
    CHECK_EQ(c->getModelId(), "e5");
    CHECK_EQ(c->getEmbeddingSize(), 4u);
    delete c;
}

int main(int argc, char** argv) { return mt::runAll(argc, argv, "Model"); }
