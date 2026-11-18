package kyo.lambda

import kyo.*

// =============================================================================
// Layer 1: Symbolic Combinators — pure, no AI effect, pre-verified
//
// Corresponds to the combinator library L from the paper (Table 1):
//   SPLIT, PEEK, MAP, FILTER, REDUCE, CONCAT, CROSS
//
// All operations are deterministic and total. The LLM (sub_M) is never called.
// The type system enforces this: none of these return `< AI`.
// =============================================================================

/** A bounded substring guaranteed to be ≤ some context window size. */
opaque type TextChunk = String
object TextChunk:
    def apply(s: String): TextChunk = s
    extension (c: TextChunk)
        def value: String    = c
        def length: Int      = c.length
        def isEmpty: Boolean = c.isEmpty
    end extension
end TextChunk

/** The full external prompt — stored outside the LLM context window. */
opaque type LongPrompt = String
object LongPrompt:
    def apply(s: String): LongPrompt = s
    extension (p: LongPrompt)
        def value: String = p
        def length: Int   = p.length
        def slice(start: Int, end: Int): TextChunk =
            TextChunk(p.substring(start.max(0), end.min(p.length)))
    end extension
end LongPrompt

/** Task types from the paper's taxonomy (Table 1, Panel B). `derives Schema` lets the Decider choose among the cases.
  */
enum TaskType derives Schema, CanEqual:
    case Search, Classify, Aggregate, Pairwise, Summarise, MultiHop
end TaskType

/** How partial results are combined at each recursion level. Symbolic ops (all except Synth) have C_⊕ = 0 per Theorem 2.
  */
enum ComposeOp derives CanEqual:
    case Concat, Best, Merge, Cross, Synth
end ComposeOp

object TaskType:
    def composeOp(t: TaskType): ComposeOp = t match
        case TaskType.Search    => ComposeOp.Best
        case TaskType.Classify  => ComposeOp.Concat
        case TaskType.Aggregate => ComposeOp.Merge
        case TaskType.Pairwise  => ComposeOp.Cross
        case TaskType.Summarise => ComposeOp.Synth
        case TaskType.MultiHop  => ComposeOp.Synth
end TaskType

/** Planning parameters, computed deterministically before any execution. Corresponds to Phase 4 of Algorithm 1 in the paper.
  *
  * @param k
  *   branching factor k* ≥ 2 (Theorem 4: k* = 2 is optimal)
  * @param tau
  *   leaf threshold τ* ≤ K; recursion stops when |P| ≤ tau
  * @param depth
  *   max recursion depth d = ⌈log_k(n/τ)⌉
  * @param compose
  *   task-specific composition operator
  */
case class PlanParams(k: Int, tau: Int, depth: Int, compose: ComposeOp):
    /** Total LLM call count per Theorem 1: N(n) = k^d + 1 */
    def totalCalls: Int = Math.pow(k.toDouble, depth.toDouble).toInt + 1

/** The symbolic combinator library — Layer 1 of the three-layer hierarchy.
  *
  * All methods are pure Scala (no effects). This is what the paper calls "pre-verified" — correctness follows from the types and simple
  * inspection, not from the LLM's behaviour.
  */
object Combinators:

    /** SPLIT: Partition a prompt into k contiguous chunks.
      *
      * Key invariant (used in Theorem 1 termination proof): ∀ chunk ∈ split(p, k): chunk.length < p.length (when k ≥ 2) This strictly
      * reduces the rank r(P) = ⌈log_k(|P|/τ)⌉ at each level.
      */
    def split(p: LongPrompt, k: Int): IndexedSeq[TextChunk] =
        require(k >= 2, s"SPLIT requires k ≥ 2, got $k")
        val n    = p.length
        val size = (n + k - 1) / k // ceiling division → equal chunks
        (0 until k)
            .map(i => p.slice(i * size, (i + 1) * size))
            .filterNot(_.isEmpty)
    end split

    /** PEEK: Extract a substring by position — no LLM, zero cost. */
    def peek(p: LongPrompt, start: Int, end: Int): TextChunk =
        p.slice(start, end)

    /** FILTER: Retain chunks satisfying a predicate. Purely symbolic. */
    def filter[A](pred: A => Boolean, items: IndexedSeq[A]): IndexedSeq[A] =
        items.filter(pred)

    /** CONCAT: Join results into one string. */
    def concat(results: IndexedSeq[String]): String =
        results.mkString(Separator)

    /** The separator CONCAT places between results, so a later level can split them apart again. */
    val Separator: String = "\n\n---\n\n"

    /** CROSS: Cartesian product — O(n²) symbolic, zero neural cost.
      *
      * Paper insight (pairwise tasks): the expensive pairing step is free; only the O(n/K) per-chunk classification calls are neural.
      */
    def cross[A, B](as: IndexedSeq[A], bs: IndexedSeq[B]): IndexedSeq[(A, B)] =
        for a <- as; b <- bs yield (a, b)

    /** REDUCE: Fold partial results using the task's composition operator.
      *
      * All cases here except Synth are purely symbolic (C_⊕ = 0). Synth requires a follow-up neural call — handled in LambdaRLM, not here.
      */
    def reduce(op: ComposeOp, results: IndexedSeq[String]): String =
        op match
            case ComposeOp.Concat | ComposeOp.Merge => concat(results)
            case ComposeOp.Best =>
                results.filterNot(_.isBlank).maxByOption(_.length).getOrElse("")
            case ComposeOp.Cross | ComposeOp.Synth => concat(results)

    /** Compute PlanParams from input size and context window.
      *
      * Implements Theorem 4: optimal k* = 2 under the linear cost model C(n) = cin·n + cout·n̄_out, C_⊕(k) = c_⊕·k. Depth: d =
      * ⌈log_2(n/τ)⌉, τ = K (context window).
      */
    def plan(inputLen: Int, contextWindow: Int, taskType: TaskType): PlanParams =
        val tau = contextWindow
        val k   = 2 // Theorem 4 optimal
        val depth =
            if inputLen <= tau then 0
            else Math.ceil(Math.log(inputLen.toDouble / tau) / Math.log(k)).toInt
        PlanParams(k, tau, depth, TaskType.composeOp(taskType))
    end plan

end Combinators
