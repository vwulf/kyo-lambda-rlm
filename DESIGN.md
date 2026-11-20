# λ-RLM in Kyo: A Design Document

## How We Got Here

*Session date: 31 March 2026*

---

## 1. The Starting Question

The conversation began with a deceptively simple question: does Claude use category theory? The answer turned out to be "not formally, but the structure is there descriptively." This led to a deeper question about whether the **chat interpreter itself** — the loop of context, memory, skills, and responses — maps into category theory, and whether the missing ingredient was simply the absence of formal proofs.

That question drove everything that followed.

---

## 2. The Categorical Structure of Chat

The candidate category for a chat session has:

- **Objects**: context states (snapshots of system prompt + memory + conversation history + loaded skills)
- **Morphisms**: transitions — a user message + model response that maps one context state to another
- **Composition**: sequential exchanges compose associatively
- **Identity**: a null (no-op) exchange

Skills behave like **functors** — structure-preserving maps from a naive response category to a skill-informed response category. Memory behaves like a **coalgebra**: state that evolves via a transition function `X → X × Output`.

But the proofs were missing. The core obstruction: **transformers lack a denotational semantics**. A matrix *is* a linear map, definitionally. A transformer forward pass produces a distribution, but there is no agreed mathematical object that *is* the transformer in the same sense. Without denotational semantics, the categorical structure remains descriptive rather than proven.

---

## 3. The Funcformer Paper

**Reference**: Tuomas Laakkonen, *Generalized Transformers from Applicative Functors* (2025).  
https://glaive-research.org/2025/02/11/Generalized-Transformers-from-Applicative-Functors.html

This paper showed that the transformer's *internal* computation — attention and MLP — generalizes to arbitrary applicative functors. The key insight: every operation in the standard transformer requires only `Applicative` structure, not `Monad`. This means you can substitute any applicative in place of `Vector N` and get a valid generalised transformer.

The concrete construction uses:
- `pair :: Applicative f => f a -> f b -> f (a, b)` — the monoidal laxator, depicted as "pants merging two tubes" in the string diagram notation
- `counit :: f a -> a` — extracting a scalar from a container (generalises summation)
- A `Ring` typeclass for multiplication

The **Funcformer** variant substitutes `CVector a = Float -> a` (the Reader monad) for `Vector N`, turning dot products into L² inner products and matrix multiplication into integral operators. The paper benchmarks this on learning to solve Poisson's equation.

**Categorical significance**: This gives transformers a partial denotational semantics — they *are* applicative functor morphisms. The base case (linear algebra, Vect) sits inside this larger structure. This was a step toward the missing proofs.

---

## 4. The λ-RLM Paper

**Reference**: Amartya Roy, Rasul Tutunov, Xiaotong Ji, Matthieu Zimmer, Haitham Bou-Ammar,  
*The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus* (arXiv:2603.20105v1, March 2026).  
https://arxiv.org/abs/2603.20105  
Code: https://github.com/lambda-calculus-LLM/lambda-RLM

This paper addressed the **long-context rot** problem: transformer accuracy decays exponentially as inputs exceed the context window (direct inference: `A(n) = A₀·ρ^(n/K)`, exponential decay).

The solution: replace open-ended recursive code generation (standard RLM's free REPL loop) with a **typed functional runtime grounded in λ-calculus**. The core framework:

```
λ-RLM ≡ fix λf. λP.
  if |P| ≤ τ* then M(P)
  else REDUCE(⊕, MAP(λpᵢ. f(pᵢ), SPLIT(P, k*)))
```

where `fix` is the Y-combinator, making recursion a first-class semantic object rather than an emergent side-effect.

**Three-layer hierarchy**:
- Layer 1 (Symbolic): `SPLIT, MAP, FILTER, REDUCE, CONCAT, CROSS, PEEK` — deterministic, pre-verified, zero cost
- Layer 2 (Planning): compute `k*, τ*, d` — pure math, 0 LLM calls
- Layer 3 (Neural): `M(Pᵢ)` where `|Pᵢ| ≤ τ* ≤ K` — the only uncertain component

**Formal guarantees**:
- **Theorem 1 (Termination)**: rank `r(P) = ⌈log_k(|P|/τ)⌉` strictly decreases at each SPLIT. Total calls: `N(n) = k^d + 1`.
- **Theorem 2 (Cost Bound)**: `T(n) ≤ (n·k/τ)·C(τ)` — linear in n/τ when ⊕ is symbolic.
- **Theorem 3 (Accuracy)**: `Aλ-RLM(n) ≥ A(τ*)^(n·k/τ) · A_⊕^d` — power-law decay vs exponential direct.
- **Theorem 4 (Optimal k)**: `k* = 2` minimises total cost under the linear cost model.

**Empirically**: λ-RLM wins 29/36 model-task comparisons against standard RLM, improves accuracy by up to +21.9 points on weak models, and reduces latency by 4.1×.

**Connection to the missing proofs**: This paper is the categorical result we were looking for. The termination proof uses a rank function — once you require morphisms (recursive calls) to be size-reducing, the category gets well-defined objects, identity, and composition with proven associativity. The open-ended REPL loop lacked this; λ-RLM's restriction to size-decreasing combinators is what closes the gap.


---

## 5. Why Scala / Kyo Is the Right Host

### The Y-Combinator Question

Untyped λ-calculus cannot be directly embedded in Scala's type system. Self-application `(λx. f(x x))` requires `x : X` where `X = X => R` — an infinite type. However, for λ-RLM specifically, the Y-combinator is a **semantic device**, not an operational necessity. The recursion is well-founded (every call strictly reduces `|P|`), so named recursion in Scala is safe and correct. Stack depth is at most `d = ⌈log_2(n/τ)⌉` — for n=1M chars and K=32K, that is 5 frames.

Where Y-style combinators genuinely matter in Kyo is for **higher-order recursion strategies** with bounded depth encoded in the effect type:

```scala
def bounded[A, S](limit: Int, f: (A => A < S) => A => A < S): A => A < (S & Abort[DepthExceeded])
```

Here Kyo's `Abort` effect encodes the termination guarantee *as a type*, which is strictly stronger than the paper's prose proof.

### The Three-Layer Separation Is Enforced by Effects

The paper's symbolic/neural separation is a *convention* in Python. In Kyo it is *enforced by the type system*:

| Layer | Paper | Python | Kyo |
|-------|-------|--------|-----|
| Symbolic combinators | "pre-verified" | convention | return type `A` (no effect) |
| Planner | pure math | convention | `PlanParams` (pure value) |
| Neural oracle | only at leaves | convention | return type `A < LLM` (only here) |

Any accidental `AI.gen` call in a combinator would fail to compile.

### Kyo-AI Primitives That Map Directly

Upstream kyo-ai (getkyo/kyo, 1.0.0-RC7) provides exactly what λ-RLM needs:

- `LLM` — the effect; `AI` is a value naming one conversation, minted with `AI.init` / `AI.initWith`
- A fresh, reset `AI` instance per call — each leaf sees a clean context (the conditional-independence assumption of Theorem 3) and branches share no state
- `Async.foreach` — real parallel fibers for the MAP step; kyo-ai supplies `Isolate[LLM, Async, LLM]` so `< LLM` work forks safely
- `ai.gen[A: Schema]` — typed leaf oracle with schema enforcement
- `ai.choose(question, options)` (Decider) — task detection as a decision. `DecisionModel` picks who answers it: `Jev`/`JevPreview` (TypeSafe, calibrated, needs `TYPESAFE_API_KEY`), `Completion` (the completion model), or `Inherit` (the config's decider; kyo-ai sets Jev only in `Config.default` when the key is present). The request and a 500-char preview go in the decision's state as named fields, the question is one plain sentence, and each `TaskType` option is described by its `@doc`; `scripts/jev_detection_probe.py` re-checks that wording against Jev
- `derives Schema` on `TaskType` — schema derivation for the decision

### What the Python Code Actually Is

The Python implementation (`rlm/lambda_rlm.py`) is a single file where:
- The "REPL" is Python's call stack (no actual sandbox needed for λ-RLM)
- Combinators are plain Python functions with no type enforcement
- "Pre-verified" means inspected by the authors, not machine-checked
- Parallel MAP is absent — branches run sequentially

The Kyo implementation improves on all four points.

---

## 6. The Design: `kyo-lambda-rlm` Project

### Project Structure

A standalone sbt project (no longer a module of the old kyo-ai fork):

```
kyo-lambda-rlm/
  build.sbt              — Scala 3.9.0, "io.getkyo" %% "kyo-ai" % "1.0.0-RC7"; needs JDK >= 25
  src/main/scala/kyo/lambda/
    Combinators.scala    — Layer 1: pure symbolic combinators + types
    LambdaRLM.scala      — Layers 2+3: task detection, planner, recursive executor
  src/test/scala/kyo/lambda/
    CombinatorsTest.scala — combinators, theorems, root combine, τ
  DESIGN.md              — This document
```

### Key Types

```scala
// Opaque types prevent accidental mixing of prompt and chunk
opaque type LongPrompt = String   // the full external document
opaque type TextChunk = String    // a bounded substring (|chunk| < |prompt|); not `Chunk`, which kyo owns

// Task taxonomy from paper Table 1 Panel B
enum TaskType derives Schema, CanEqual:
  case Search, Classify, Aggregate, Pairwise, Summarise, MultiHop

// Composition operator — determines how partial results combine
enum ComposeOp derives CanEqual:
  case Concat, Best, Merge, Cross, Synth

// Computed before any execution (Theorem 4: k* = 2 is optimal)
case class PlanParams(k: Int, tau: Int, depth: Int, compose: ComposeOp):
  def totalCalls: Int = Math.pow(k, depth).toInt + 1   // k^d leaves + 1 typed root
```

τ is in characters: `(contextWindowTokens − 8192) × 3`, from `AI.config.modelContextWindow`.

### The Recursive Executor

Every branch has one shape: parallel MAP of `phiStr` over the SPLIT chunks, a symbolic combine, then one typed root call.

```scala
def phi[A: Schema](p, params, si): A < (LLM & Async) =
  if p.length <= params.tau then subM[A](p, si)                 // leaf
  else mapChunks(p, params, si).map { parts =>
    val evidence = combine(params.compose, parts)                // REDUCE, or CROSS over distinct labels
    if evidence.length > params.tau && evidence.length < p.length then phi[A](LongPrompt(evidence), params, si)
    else subM[A](LongPrompt(evidence), si)                       // the "+1" typed call
  }

def phiStr(p, params, si): String < (LLM & Async) =             // below the root: String partials
  if p.length <= params.tau then subM[String](p, si)
  else mapChunks(p, params, si).map { parts =>
    val combined = reduce(params.compose, parts)                 // symbolic; CROSS waits for the root
    if params.compose == Synth && combined.length <= params.tau then subM[String](LongPrompt(combined), si)
    else combined
  }

def mapChunks(p, params, si) = Async.foreach(split(p, params.k))(c => phiStr(LongPrompt(c.value), params, si))

def subM[A: Schema](p, si): A < LLM =                           // the only generation site
  oneShot(ai => systemMessage(si) andThen ai.userMessage(p.value) andThen ai.gen[A])
```

Calls: 1 (detection) + k^d (leaves) + 1 (root), plus one per internal node for Synth.

### Public API

```scala
def run[A: Schema](prompt: String, systemInstruction: String = "")(using Frame): A < (LLM & Async)
def runWithTask[A: Schema](prompt: String, taskType: TaskType, systemInstruction: String = "")(using Frame): A < (LLM & Async)
def planFor(promptLen: Int, taskType: TaskType)(using Frame): PlanParams < LLM
```

### Usage Example

```scala
// LLM.run discharges LLM, leaving Async & Abort[AIGenException]
LLM.run(
  LambdaRLM.run[String](longDocument, systemInstruction = "Summarise the main argument in 3 bullet points.")
)

// Known task type (no detection call), explicit config
LLM.run(config)(LambdaRLM.runWithTask[String](corpus, TaskType.Search, "Find all mentions of the defendant's alibi."))

// Cost before running
LLM.run(LambdaRLM.planFor(corpus.length, TaskType.Aggregate))
```

---

## 7. The Categorical Picture, Completed

The conversation traced a path from "does Claude use category theory?" to a working module with formal guarantees. Here is the full tower:

```
Layer 4: Chat interpreter (context + memory + skills)
         → Markov category over token sequences
         → Traced monoidal structure for memory feedback loop
         → MISSING PROOFS (denotational semantics of transformer still open)

Layer 3: λ-RLM control structure
         → Kleisli category over the prompt monad
         → Y-combinator provides traced feedback (fix = trace)
         → PROVEN: termination (Theorem 1), cost (Theorem 2), accuracy (Theorem 3)

Layer 2: kyo-ai LLM effect
         → Algebraic effect + deep handler (Kyo's `ArrowEffect` primitive: an operation
           I[A] ⇝ O[A] suspended with its continuation; not a Hughes `Arrow`)
         → Effect row S as a Scala 3 intersection type in `A < S`; handlers discharge
           effects from S (Leijen-style row typing, Plotkin–Pretnar handlers)
         → Programs `A => B < S` are Kleisli arrows of the effect-indexed monad `_ < S`
         → Per-instance conversation state lives in the handler; AI values name conversations
         → Skills as natural transformations between functor categories
         → fresh instances / AI.forget / AI.fresh give isolation (coherence conditions)

Layer 1: Transformer internals (Funcformer)
         → Applicative functor morphisms
         → Vect as base case; generalises to CVector, Tree, Distribution
         → PARTIAL: denotational semantics for attention/MLP

Layer 0: Linear algebra
         → Vect: symmetric monoidal category
         → FULLY PROVEN: Mac Lane coherence, tensor, direct sum
```

Each layer sits strictly above the previous. The λ-RLM is the layer where the missing proofs *were actually found* — not for the full chat interpreter (Layer 4 remains open), but for the recursive control structure that makes long-context reasoning tractable.

The key insight connecting all layers: **restricting morphisms to size-decreasing transformations** is what closes the categorical gap. The open-ended REPL loop (standard RLM) lacks a rank function; its morphisms don't reduce object size; the category has no identity up to the termination condition. λ-RLM's combinator discipline restores all three.

---

## 8. What Remains Open (For Tomorrow)

### Immediate (code)
The fork-era items (missing `phiStr`/`subM`, `Kyo.collect` misuse, `results.head` dropping branches) are resolved in the upstream port.
1. **Live run**: exercise `run` end to end against a real provider (needs an API key) and check the call count against Theorem 1.
2. **τ calibration**: `charsPerToken = 3` and `reservedTokens = 8192` are conservative guesses; measure with the provider's tokenizer.
3. **Test double**: upstream's `TestCompletionServer` is test-only and unpublished; a small local fake would let `phi` be tested without a network.

### Design extensions
4. **Agent-based λ-RLM**: Wrap `LambdaRLM.run` in `Agent.run` for persistent long-document processing with stateful context between calls.
5. **Ellara integration**: Morphological decomposition chains in Kannada (verb root → verbal noun → nominalized → dative) map directly onto the Tree applicative from the Funcformer paper — the `TaskType.MultiHop` path handles this naturally.
6. **Cost metering**: accumulate token spend across the `k^d` leaf calls — upstream's `Observe` / `AIStats` may already cover this, so check before building it.
7. **Custom compose operators**: Allow callers to provide `(IndexedSeq[A]) => A` as the reduce function, removing the `String` intermediate for structured result types.

---

## 9. References

### Papers (in order of appearance)

1. **Vaswani et al.** — *Attention Is All You Need* (2017).  
   arXiv:1706.03762. The original transformer.

2. **McBride & Paterson** — *Applicative Programming with Effects* (2008).  
   http://strictlypositive.org/IdiomLite.pdf. Original applicative functor paper.

3. **Laakkonen, Tuomas** — *Generalized Transformers from Applicative Functors* (Feb 2025).  
   https://glaive-research.org/2025/02/11/Generalized-Transformers-from-Applicative-Functors.html  
   Related: *On the anatomy of attention* (arXiv:2407.02423), *A pattern language for ML tasks* (arXiv:2407.02424).

4. **Li et al.** — *Neural Operator* (2021). arXiv:2108.08481.

5. **Li et al.** — *Fourier Neural Operator* (2020). arXiv:2010.08895.

6. **Roy, Tutunov, Ji, Zimmer, Bou-Ammar** — *The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus* (March 2026).  
   arXiv:2603.20105v1.  
   Code: https://github.com/lambda-calculus-LLM/lambda-RLM

7. **Zhang, Kraska, Khattab** — *Recursive Language Models* (2026). arXiv:2512.24601.

8. **Fritz, Tobias** — *A synthetic approach to Markov kernels, conditional independence and theorems on sufficient statistics* (2020). For Markov categories.

9. **Joyal, Street, Verity** — *Traced Monoidal Categories* (1996). For the feedback loop / memory structure.

10. **Spivak, David** — *Polynomial Functors* (2021). For dynamical systems / coalgebraic memory.

11. **Plotkin & Pretnar** — *Handling Algebraic Effects* (LMCS 2013). arXiv:1312.1399.  
    Effect handlers as homomorphisms out of free models; the semantics behind `ArrowEffect.handle`.  
    Breakdown: https://vwulf.github.io/ettuge/Deep-Dives/textbooks/plotkin-pretnar-handling-algebraic-effects

12. **Leijen, Daan** — *Koka: Programming with Row-polymorphic Effect Types* (MSFP 2014). arXiv:1406.2061.  
    Row-typed effect inference; Kyo's `S` plays the role of Koka's effect row, with intersection instead of row extension.  
    Breakdown: https://vwulf.github.io/ettuge/Deep-Dives/textbooks/leijen-koka-row-polymorphic-effects

13. **Leijen, Daan** — *Type Directed Compilation of Row-Typed Algebraic Effects* (POPL 2017); extended as *Algebraic Effects for Functional Programming*, MSR-TR-2016-29.  
    User-defined handlers with row types, tail-resumption optimisation, and a selective CPS translation: the same shape as Kyo's suspend/continue kernel.  
    Breakdown: https://vwulf.github.io/ettuge/Deep-Dives/textbooks/leijen-type-directed-compilation-row-typed-effects

14. **Leijen, Daan** — *Structured Asynchrony with Algebraic Effects*, MSR-TR-2017-21 (2017).  
    async/await, interleaving, cancellation and promises as handlers; the counterpart of Kyo's `Async`/`Abort`/`Scope` used by `Async.foreach` in the λ-RLM executor.  
    Breakdown: https://vwulf.github.io/ettuge/Deep-Dives/textbooks/leijen-structured-asynchrony-algebraic-effects

### Code

- **kyo-ai**: https://github.com/getkyo/kyo (kyo-ai module)  
  Key files: `AI.scala`, `LLM.scala`, `Decider.scala`, `Agent.scala`, `Tool.scala`, `ai/Config.scala`

- **kyo-lambda-rlm** (this work): standalone project at  
  `/Users/vishwas/code/kyo/kyo-lambda-rlm/` (ported from the retired vwulf/kyo-ai fork, commit ebd5324)

### Background (Kyo effect system)

- **Kyo documentation**: https://getkyo.io  
- **Kyo docs as a book** (reading order + section links into getkyo.io, v1.0.0-RC7): https://vwulf.github.io/ettuge/Deep-Dives/textbooks/kyo-book — see the kyo-kernel chapter for `ArrowEffect`/`ContextEffect` and handlers, and kyo-ai for `LLM`/`AI`/`Agent`  
- Relevant effect primitives: `LLM`, `AI.initWith`, `Async.foreach`, `Decider` (`choose`), `derives Schema`
- Release notes: https://github.com/getkyo/kyo/releases/tag/v1.0.0-RC7
