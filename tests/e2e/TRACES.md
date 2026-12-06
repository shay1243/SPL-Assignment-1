# Hand traces for the end-to-end tests

How to read these:
- `t` = tokens per block = block_size / embedding_size. In almost all tests t = 2 (block 4, embedding 2).
- Each cycle: (1) new arrivals (maybe rejected) → (2) admission, in the policy's order → (3) `act()` once per active request.
- One `act()` = one token (prompt token, then output tokens). A request finishes in the cycle of its last token.
- `cycles=` in the summary = number of cycles that ran = last cycle + 1.
- Blocks a request needs = ceil((prompt tokens + max_output_tokens) / t). If that is more than the slots of *every* GPU → rejected on arrival.
- A block gets its key (all tokens from the start up to its last token) when it becomes full.
  When the request finishes, keyed blocks stay as **idle cached** blocks; the last, half-full block is deleted.
- New block → lowest **empty** slot; if none → evict the lowest **idle** block (counts as an eviction).
- A new block is allocated by the `act()` whose token needs it (the first token of a block), not when the
  previous block becomes full (spec 4.4.5: `act` computes ONE token).
- A request that finishes releases its blocks right away, inside the act phase (spec 4.1). So a request that
  acts LATER in the same cycle can already use the freed (empty) slot (07 arrivalOrder).

Assumptions (things the spec does not say 100% clearly; check the forum):
- A generative request stops when its scripted output runs out, even if `max_output_tokens` is bigger (03, 08).
- The output is the *tokenized* scripted output (punctuation removed), joined by single spaces (12).
- An empty output prints `finished <id> cycle=<c> gpu=<g>: ` (with the space after `:`) (05).
- Embedding output is `[v1, v2, ...]` (this format is in the spec PDF). The numbers come from
  `tests/tools/embed_ref` (a copy of the supplied hash function), not from our code.

---

## 01_empty
No requests. `step()` has nothing to do on the first call → `cycles=0`.

## 02_single_generative
"a b c" + "x y" (max 2). 5 tokens → 3 blocks ≤ 4 slots.
c0 a, c1 b, c2 c, c3 x, c4 y → `finished 1 cycle=4`, `cycles=5`.

## 03_truncate_and_short_script
- R1 "one two" + "alpha beta gamma delta" cut to max 2 → acts: c0 one, c1 two, c2 alpha, c3 beta → finished c3, output "alpha beta".
- R2 "hello" + "hi" (max 5): c0 hello, c1 hi → the script is used up → finished c1.
- Output in time order: R2 (c1) first, then R1 (c3).

## 04_rejected_and_embedding
GPU0 has 1 slot, GPU1 has 2 slots (block_size 4).
- R1 embedding, model e (embedding 4): workspace = ceil(2·4 / 4) = 2 blocks. Fits only GPU1 → `gpu=1`. 1 token → finished c0.
- R2 generative, model g (t = 2): "a b c d" + max 1 → 5 tokens → 3 blocks > 1 and > 2 → `rejected 2 cycle=0`.
  It is printed on arrival, so it comes before R1's `finished` line.
- R3 embedding "hello there" arrives c1, GPU1 is free again → c1, c2 → finished c2.

## 05_prefix_spec_example  (the example of spec section 4.2)
- R1 "a b c", no output. c0 a (slot0), c1 b → block [a b] full, key "a b"; c2 c → new block slot1 → done.
  [a b] stays idle cached, [c] is half-full → deleted. `finished 1 cycle=2 gpu=0: ` (empty output).
- R2 "a b c" + "x y", arrives c3. Cached prefix: "a b" → h = 2 tokens, 1 block.
  Needs: new = ceil((3 - 2 + 2)·2 / 4) = 2 blocks, + 1 idle cached block = 3 ≤ 4 → admitted. **cache_hits = 1**.
  c3 c (new block), c4 x → [c x] full, key "a b c x"; c5 y (new block) → finished c5. [y] deleted.
- R3 "a b c x y z" + "w", arrives c6. Chain: "a b" ✓, "a b c x" ✓, "a b c x y z" ✗ → h = 4, 2 blocks.
  Needs ceil((6 - 4 + 1)·2 / 4) = 2 new + 2 idle = 4 ≤ 4. **cache_hits = 3**.
  c6 y, c7 z → full, key; c8 w → finished c8. `cycles=9`.

## 06_eviction  (GPU with 3 slots)
- R1 "a b c" + "d": c0 a (slot0), c1 b → key "a b", new slot1; c2 c, c3 d → key "a b c d", finished c3.
  Slots: 0 = "a b" (idle), 1 = "a b c d" (idle), 2 = empty.
- R2 "e f g" + "h", arrives c4 (no cached prefix): c4 e → slot2 (empty first!);
  c5 f → key "e f"; c6 g → new block: no empty slot → evict slot0 "a b" (**eviction 1**);
  c7 h → key "e f g h", finished c7.
- R3 "a b c" + "d", arrives c8. Its chain starts with "a b", which was evicted → h = 0
  (the block "a b c d" alone is useless: the chain stops at the first missing block).
  c8 a → no empty slot → evict slot0 "e f g h" (**eviction 2**);
  c9 b → key "a b"; c10 c → new block → evict lowest idle = slot1 "a b c d" (**eviction 3**);
  c11 d → finished c11. `cycles=12 cache_hits=0 evictions=3`.

## 07_policy_arrivalOrder / 07_policy_shortestJob  (GPU with 4 slots, all arrive at c0)
Blocks: R1 = ceil(7/2) = 4, R2 = 2, R3 = 2.
- **arrivalOrder** (R1, R2, R3): R1 takes all 4 slots; R2, R3 wait. R1 runs c0–c6 (7 tokens), finished c6,
  leaving 3 idle cached blocks + 1 empty slot. c7: R2 and R3 are admitted (2 + 2 ≤ 4).
  c7: R2 p → empty slot3, R3 m → evict slot0 (1). c8: q, n → both blocks full (keys).
  c9: R2 r → new block → evict slot1 (2) → R2 finishes and releases at once: [r] has no key → deleted,
  slot1 is EMPTY again. Then R3 o → takes empty slot1 (no eviction) → finishes. `evictions=2`.
  (Both finish in c9 → printed in activation order: R2, R3.)
  Fixed 5/12: this test used to expect 3 (it assumed eager allocation). Checked with an independent
  simulator of the spec: only eager allocation, or releasing after the whole act phase, gives 3.
- **shortestJob** (R2, R3, R1): R2 and R3 run c0–c2 and finish c2. R1 is admitted c3, runs c3–c9.
  R1 evicts the two idle blocks "p q" and "m n" at c6 and c8 → `evictions=2`.

## 08_policy_arrivalOrder / 08_policy_longestPrefix  (GPU with 4 slots)
R1 "a b c d" + "z" runs c0–c4 and leaves idle cached "a b" (slot0) and "a b c d" (slot1).
At c5 two requests arrive:
- R2 "x y" + max 3 (script "w"): h = 0, needs ceil(5/2) = 3 blocks.
- R3 "a b c d e" + "f": h = 4 → needs 1 new block + 2 idle = 3.
- **arrivalOrder** (R2 first): R2 reserves 3 → only 1 slot left → R3 waits.
  R2: c5 x, c6 y, c7 w (script used up) → finished c7. c8: R3 admitted (cache_hits 2), c8 e, c9 f → finished c9.
- **longestPrefix** (R3 first, h = 4 > 0): R3 admitted at c5 (cache_hits 2), then only 1 slot left → R2 waits.
  R3: c5 e, c6 f → finished c6. c7: R2 admitted. c7 x (slot3), c8 y → full, c9 w → new block → evict slot0 "a b" (1) → finished c9.

## 09_multi_gpu_copy  (2 GPUs × 4 slots)
- R1 "a b c d" + "z" → tie between the GPUs → GPU0. Leaves "a b", "a b c d" idle on GPU0.
- c5: R2 "p q r s t u" + "v" (4 blocks, no prefix anywhere) → tie → GPU0. It reserves all 4 slots of GPU0.
- c5: R3 "a b c d e" + "f": GPU0 has its prefix but no room now (needs 3, has 0).
  GPU1 has room (needs 3 without cache) → GPU1.
  GPU0 has a longer cached prefix (4 tokens) → copy "a b" and "a b c d" to GPU1 (`copyMemoryFromOtherGPU`),
  then R3 acquires them → **cache_hits = 2**. Now it needs only 1 new block.
  c5 e, c6 f → `finished 3 cycle=6 gpu=1`.
- R2 on GPU0: c5 p, c6 q, …; at c9 and c11 it needs new blocks and evicts "a b" and "a b c d" → `evictions=2`.
  Finished c11.

## 10_config_example  (ConfigExample.json from the course; GPU0 = 8 slots, GPU1 = 16 slots, t = 2)
- R1 (c0): 6 prompt tokens + max 3 → 5 blocks → tie → GPU0. c0–c5 prompt, c6 paris, c7 is, c8 the → finished c8.
- R2 (c1): embedding, 4 tokens, workspace ceil(2·4/8) = 1 block → tie → GPU0. c1–c4 → finished c4.
- R3 (c2): "hello world" + max 5 → ceil(7/2) = 4 blocks. GPU0 at c2: 2 blocks of R1 + 3 still reserved by R1
  + 1 for R2 = 6 used → only 2 free → GPU1. c2 hello, c3 world, c4 hi, c5 there → finished c5.
- R4 (c12): "what is the capital of italy": on GPU0, R1 left the keys "what is" and "what is the capital"
  → h = 4, 2 blocks → GPU0 (most cached blocks). **cache_hits = 2**. c12 of, c13 italy, c14 rome → finished c14.
- Cycles 9–11 are empty but still counted (R4 is pending). `cycles=15`.

## 11_duplicate_prefix  (GPU with 4 slots)
R1 and R2 are identical ("a b c" + "x") and run at the same time.
- c1: both fill a block with the key "a b". R1 gets it first. R2's block is a **duplicate** → no key.
- c3: same for "a b c x". When they finish, R2's blocks have no key → deleted (slots 1 and 3 become empty).
- R3 "a b c x y" + "z" (c4): h = 4 (R1's blocks) → cache_hits 2. Its new block goes to the empty slot1
  → **no eviction**. If R2's duplicate blocks had been kept, R3 would have to evict → `evictions=1` (wrong).

## 12_tokenizer_punctuation
"Hello, world!" → [Hello, world]. "Hi... there, friend!" → [Hi, there, friend], cut to 2 → "Hi there".
c0 Hello, c1 world, c2 Hi, c3 there → finished c3.
