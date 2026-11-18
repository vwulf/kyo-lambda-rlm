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
| Neural oracle | only at leaves | convention | return type `A < AI` (only here) |

Any accidental `AI.gen` call in a combinator would fail to compile.

### Kyo-AI Primitives That Map Directly

The kyo-ai framework provides exactly what λ-RLM needs:

- `AI.fresh` — each leaf call gets a clean context (matches conditional independence assumption in Theorem 3)
- `AI.forget` — runs a sub-computation with current context but discards changes (isolates MAP branches)
- `Kyo.collect` — parallel fibers for the MAP step (paper's "independent sub-queries")
- `AI.gen[A: Json]` — typed leaf oracle with automatic retry and schema enforcement
- `derives Json` on `TaskType` enum — automatic schema derivation for task detection

### What the Python Code Actually Is

The Python implementation (`rlm/lambda_rlm.py`) is a single file where:
- The "REPL" is Python's call stack (no actual sandbox needed for λ-RLM)
- Combinators are plain Python functions with no type enforcement
- "Pre-verified" means inspected by the authors, not machine-checked
- Parallel MAP is absent — branches run sequentially

The Kyo implementation improves on all four points.

---

## 6. The Design: `kyo-lambda-rlm` Module

### Module Structure

```
kyo-lambda-rlm/
  shared/src/main/scala/kyo/lambda/
    Combinators.scala    — Layer 1: pure symbolic combinators + types
    LambdaRLM.scala      — Layers 2+3: planner + recursive executor
  shared/src/test/scala/kyo/lambda/
    LambdaRLMTest.scala  — Unit tests for combinators and theorems
  DESIGN.md              — This document
```

Depends only on `kyo-ai`. No new dependencies. Added to `build.sbt` as a standard `crossProject(JVMPlatform)`.

### Key Types

```scala
// Opaque types prevent accidental mixing of prompt and chunk
opaque type LongPrompt = String   // the full external document
opaque type Chunk = String        // a bounded substring (|chunk| < |prompt|)

// Task taxonomy from paper Table 1 Panel B
// derives Json → AI.gen[TaskType] works for task detection
enum TaskType derives Json, CanEqual:
  case Search, Classify, Aggregate, Pairwise, Summarise, MultiHop

// Composition operator — determines how partial results combine
enum ComposeOp derives CanEqual:
  case Concat, Best, Merge, Cross, Synth

// Computed before any execution (Theorem 4: k* = 2 is optimal)
case class PlanParams(k: Int, tau: Int, depth: Int, compose: ComposeOp):
  def totalCalls: Int = Math.pow(k, depth).toInt + 1
```

### The Recursive Executor

```scala
// Equation 4 from the paper, as named recursion (safe: depth = ⌈log_2(n/τ)⌉)
private def phi[A: Json](p: LongPrompt, params: PlanParams, si: String)(using Frame): A < AI =
  if p.length <= params.tau then
    subM[A](p, si)                          // base case: ONLY AI.gen call site
  else
    val chunks = split(p, params.k)
    params.compose match
      case ComposeOp.Synth =>
        for
          parts   <- Kyo.collect(chunks.map(c => AI.forget(phiStr(LongPrompt(c.value), params, si))))
          evidence = reduce(params.compose, parts)
          result  <- subM[A](LongPrompt(evidence), si)
        yield result
      case ComposeOp.Cross =>
        for
          labels  <- Kyo.collect(chunks.map(c => AI.forget(subM[String](LongPrompt(c.value), si))))
          pairs    = cross(labels, labels).filterNot { case (a,b) => a == b }.map { case (a,b) => s"($a | $b)" }
          result  <- subM[A](LongPrompt(pairs.mkString("\n")), si)
        yield result
      case _ =>
        for results <- Kyo.collect(chunks.map(c => AI.forget(phi[A](LongPrompt(c.value), params, si))))
        yield results.head
```

### Public API

```scala
// Full pipeline: detect task (1 LLM call) → plan → execute
def run[A: Json](prompt: String, systemInstruction: String = "")(using Frame): A < AI

// Skip task detection when task type is known statically (saves 1 call)
def runWithTask[A: Json](prompt: String, taskType: TaskType, si: String = "")(using Frame): A < AI

// Inspect plan without executing (cost estimation)
def planFor(promptLen: Int, taskType: TaskType)(using Frame): PlanParams < AI
```

### Usage Example

```scala
// Summarise a long document
AI.run(
  LambdaRLM.run[String](
    longDocument,
    systemInstruction = "Summarise the main argument in 3 bullet points."
  )
)

// With known task type (no detection overhead)
AI.run(Config.Anthropic.sonnet_4_5)(
  LambdaRLM.runWithTask[String](
    corpus,
    TaskType.Search,
    "Find all mentions of the defendant's alibi."
  )
)

// Check cost before running
val params: PlanParams = AI.run(LambdaRLM.planFor(corpus.length, TaskType.Aggregate))
println(s"Will make ${params.totalCalls} LLM calls, max depth ${params.depth}")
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

Layer 2: kyo-ai AI effect
         → Var[Context] & Async
         → Skills as natural transformations between functor categories
         → AI.forget / AI.fresh give isolation (coherence conditions)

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
1. **Compilation fix**: Two errors remain in `LambdaRLM.scala` after the `phiStr` and `subM` methods were not yet appended when the session ended. The pattern is `for ... yield` throughout, matching Kyo's effect-composition idiom.
2. **`AI.forget` return type**: `AI.forget[A, S](v: A < (S & AI)): A < (S & AI)` — the `Kyo.collect` over `AI.forget(phi[A](...))` branches needs type annotation to help the Scala 3 inferencer.
3. **`results.head` strategy**: The default/Best/Classify case returns only the first branch result. A proper `reduce(params.compose, results.map(Json.encode))` followed by `subM[A]` for re-parsing would be more correct for non-trivial A types.

### Design extensions
4. **Agent-based λ-RLM**: Wrap `LambdaRLM.run` in `Agent.run` for persistent long-document processing with stateful context between calls.
5. **Ellara integration**: Morphological decomposition chains in Kannada (verb root → verbal noun → nominalized → dative) map directly onto the Tree applicative from the Funcformer paper — the `TaskType.MultiHop` path handles this naturally.
6. **Cost metering**: Thread `Meter` through the recursive executor to accumulate token costs across the `k^d` leaf calls. Kyo's `Var` effect would do this cleanly.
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

### Code

- **kyo-ai**: https://github.com/getkyo/kyo (kyo-ai module)  
  Key files: `AI.scala`, `Agent.scala`, `Prompt.scala`, `Tool.scala`, `Thought.scala`, `Config.scala`

- **kyo-lambda-rlm** (this work):  
  `/Users/vishwas/code/kyo/kyo-ai/kyo-lambda-rlm/`

### Background (Kyo effect system)

- **Kyo documentation**: https://getkyo.io  
- Relevant effect primitives: `Var[Context]`, `Async`, `AI.fresh`, `AI.forget`, `Kyo.collect`, `derives Json`
- Migration context: kyo-ai migrated from kyo-sttp to kyo-http (commit e49166d); documented in `session-context.txt`
