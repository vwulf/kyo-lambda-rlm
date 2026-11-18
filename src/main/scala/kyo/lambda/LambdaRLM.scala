package kyo.lambda

import kyo.*
import kyo.lambda.Combinators.*

/** λ-RLM on upstream kyo-ai (1.0.0-RC7).
  *
  * Programs are typed `< (LLM & Async)`; discharge them with `LLM.run`, which leaves `Async & Abort[AIGenException]`.
  *
  * Every neural call runs on its own fresh `AI` instance that is reset afterwards, so branches share no conversation state. That is what
  * makes the MAP step safe to fan out with `Async.foreach` (kyo-ai provides the `Isolate[LLM, Async, LLM]` it needs).
  */
object LambdaRLM:

    /** Rough characters per token used to turn the model's context window (tokens) into a leaf threshold τ (characters). Conservative on
      * purpose: under-estimating τ costs extra leaves, over-estimating it overflows the window.
      */
    val charsPerToken: Int = 3

    /** Tokens held back from the window for instructions and the model's reply. */
    val reservedTokens: Int = 8192

    // =========================================================================
    // Public API
    // =========================================================================

    /** Run λ-RLM on a long prompt, returning a typed result A.
      *
      * LLM calls: 1 (task detection) + k^d (leaves) + 1 (typed root), plus one per internal node for synthesis tasks.
      */
    def run[A: Schema](prompt: String, systemInstruction: String = "")(using Frame): A < (LLM & Async) =
        val p = LongPrompt(prompt)
        detectTask(p, systemInstruction).map(taskType => runWithTask[A](prompt, taskType, systemInstruction))

    /** Run λ-RLM with a known TaskType — skips task detection (saves 1 LLM call). */
    def runWithTask[A: Schema](prompt: String, taskType: TaskType, systemInstruction: String = "")(using
        Frame
    ): A < (LLM & Async) =
        val p = LongPrompt(prompt)
        planFor(p.length, taskType).map(params => phi[A](p, params, systemInstruction))

    /** The PlanParams this prompt length would run with, without executing anything. */
    def planFor(promptLen: Int, taskType: TaskType)(using Frame): PlanParams < LLM =
        AI.config.map(config => plan(promptLen, leafThreshold(config.modelContextWindow), taskType))

    /** τ in characters for a context window of `contextWindowTokens`. */
    def leafThreshold(contextWindowTokens: Int): Int =
        (contextWindowTokens - reservedTokens).max(1024) * charsPerToken

    // =========================================================================
    // Layer 2: Task detection
    // =========================================================================

    /** Classify the task from a 500-char PEEK preview: exactly 1 bounded decision.
      *
      * Uses `Decider.choose` rather than free generation: choosing one enum case is exactly a decision, and with `TYPESAFE_API_KEY` set
      * kyo-ai routes it to Jev for a calibrated choice.
      */
    private[lambda] def detectTask(p: LongPrompt, si: String)(using Frame): TaskType < LLM =
        val preview = peek(p, 0, 500).value
        val question =
            "Classify the task type for this long-context reasoning request.\n\n" +
                (if si.nonEmpty then s"Task context: $si\n\n" else "") +
                s"Document preview (first 500 chars):\n$preview"
        oneShot(_.choose(question, TaskType.values.toSeq))
    end detectTask

    // =========================================================================
    // Layer 3: Recursive executor Φ
    // =========================================================================

    /** Recursive executor Φ — the fixed point of the λ-RLM combinator.
      *
      * Every branch has the same shape: MAP `phiStr` over the SPLIT chunks (in parallel), combine the partial results symbolically (REDUCE, or
      * CROSS for pairwise tasks), then make one typed call at the root.
      *
      * Termination (Theorem 1): rank r(P) = ⌈log_k(|P|/τ)⌉. SPLIT yields chunks of size ⌈|P|/k⌉ < |P| (k ≥ 2), strictly decreasing rank.
      */
    private[lambda] def phi[A: Schema](p: LongPrompt, params: PlanParams, si: String)(using Frame): A < (LLM & Async) =
        if p.length <= params.tau then subM[A](p, si)
        else
            mapChunks(p, params, si).map { parts =>
                val evidence = combine(params.compose, parts)
                // The combined evidence normally fits; if it does not, recurse only while the input strictly shrinks (keeps Theorem 1).
                if evidence.length > params.tau && evidence.length < p.length then phi[A](LongPrompt(evidence), params, si)
                else subM[A](LongPrompt(evidence), si)
            }

    /** Φ specialised to String partial results, used below the root.
      *
      * Symbolic ops (Concat, Merge, Best, Cross) reduce with no neural cost (C_⊕ = 0, Theorem 2). Synth spends one neural call per internal
      * node, and only when the combined evidence fits the leaf threshold; otherwise it passes the concatenation up.
      */
    private[lambda] def phiStr(p: LongPrompt, params: PlanParams, si: String)(using Frame): String < (LLM & Async) =
        if p.length <= params.tau then subM[String](p, si)
        else
            mapChunks(p, params, si).map { parts =>
                // Below the root everything stays symbolic: CROSS waits for the root, so its labels are only concatenated here.
                val combined = reduce(params.compose, parts.toIndexedSeq)
                if params.compose == ComposeOp.Synth && combined.length <= params.tau then subM[String](LongPrompt(combined), si)
                else combined
            }

    /** MAP: Φ over each SPLIT chunk, as parallel fibers. */
    private def mapChunks(p: LongPrompt, params: PlanParams, si: String)(using Frame): Chunk[String] < (LLM & Async) =
        Async.foreach(split(p, params.k))(c => phiStr(LongPrompt(c.value), params, si))

    /** Root-level symbolic combination. Pairwise tasks split the partial results back into labels and pair the distinct ones (CROSS);
      * every other op is REDUCE.
      */
    private[lambda] def combine(op: ComposeOp, parts: Seq[String]): String =
        op match
            case ComposeOp.Cross =>
                val labels = parts.flatMap(_.split(Separator)).map(_.trim).filter(_.nonEmpty).distinct.toIndexedSeq
                cross(labels, labels)
                    .collect { case (a, b) if a != b => s"($a | $b)" }
                    .mkString("\n")
            case other => reduce(other, parts.toIndexedSeq)
        end match
    end combine

    // =========================================================================
    // Leaf: sub_M — the only generation site
    // =========================================================================

    /** sub_M: one bounded generation on a fresh instance. */
    private[lambda] def subM[A: Schema](p: LongPrompt, si: String)(using Frame): A < LLM =
        oneShot { ai =>
            val instruct = if si.nonEmpty then ai.systemMessage(si) else Kyo.unit
            instruct.andThen(ai.userMessage(p.value)).andThen(ai.gen[A])
        }

    /** Run `f` on a fresh AI instance and discard its conversation afterwards, as `AI.gen` does for one-shots. */
    private def oneShot[A](f: AI => A < LLM)(using Frame): A < LLM =
        AI.initWith(ai => f(ai).map(r => ai.reset.andThen(r)))

end LambdaRLM
