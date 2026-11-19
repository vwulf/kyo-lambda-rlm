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
      * LLM calls: 1 (task detection) + k^d (leaves) + 1 (typed root), plus one per internal node for synthesis tasks. `decisions` picks the
      * model for the detection call (e.g. [[DecisionModel.Jev]]); the default keeps the surrounding config's choice.
      */
    def run[A: Schema](prompt: String, systemInstruction: String = "", decisions: DecisionModel = DecisionModel.Inherit)(using
        Frame
    ): A < (LLM & Async) =
        val p = LongPrompt(prompt)
        detectTask(p, systemInstruction, decisions).map(taskType => runWithTask[A](prompt, taskType, systemInstruction))
    end run

    /** Run λ-RLM with a known TaskType — skips task detection (saves 1 LLM call). */
    def runWithTask[A: Schema](prompt: String, taskType: TaskType, systemInstruction: String = "")(using
        Frame
    ): A < (LLM & Async) =
        val p = LongPrompt(prompt)
        planFor(p.length, taskType).map(params => phi[A](p, params, systemInstruction))
    end runWithTask

    /** The TaskType `run` would detect for this prompt: one Decider choice over a 500-char preview. */
    def detect(prompt: String, systemInstruction: String = "", decisions: DecisionModel = DecisionModel.Inherit)(using
        Frame
    ): TaskType < LLM =
        detectTask(LongPrompt(prompt), systemInstruction, decisions)

    /** The PlanParams this prompt length would run with, without executing anything. */
    def planFor(promptLen: Int, taskType: TaskType)(using Frame): PlanParams < LLM =
        AI.config.map(config => plan(promptLen, leafThreshold(config.modelContextWindow), taskType))

    /** One leaf call on `chunk` as Φ makes it for `taskType`, returning the partial result Φ would combine ("" for a Search chunk without
      * the answer). For inspecting a run, not needed to use one.
      */
    def leafResult(chunk: String, taskType: TaskType, systemInstruction: String = "")(using Frame): String < LLM =
        leaf(LongPrompt(chunk), TaskType.composeOp(taskType), systemInstruction, Input.Source)

    /** τ in characters for a context window of `contextWindowTokens`. */
    def leafThreshold(contextWindowTokens: Int): Int =
        (contextWindowTokens - reservedTokens).max(1024) * charsPerToken

    // =========================================================================
    // Layer 2: Task detection
    // =========================================================================

    /** Classify the task from a 500-char PEEK preview: exactly 1 bounded decision.
      *
      * Uses `Decider.choose` rather than free generation: choosing one enum case is exactly a decision, which a decision model such as
      * TypeSafe's Jev answers with calibrated probabilities. `decisions` scopes that choice to this one call; with
      * [[DecisionModel.Inherit]] it follows the config, which has Jev only when built by `Config.default` with `TYPESAFE_API_KEY` set.
      *
      * The request and the preview go in the decision's state as named fields, the question stays one plain sentence that refers to them,
      * and each option carries its `@doc` description (see [[TaskType]]). Probed against jev-latest on 14 requests over 6 kinds of
      * document: this shape picked the intended type in all 14 and put ≥ 0.74 on it, where the earlier single prompt-style question (the
      * request and preview pasted into it, bare option names) missed one ("main themes across these interviews" as Aggregate) and went as
      * low as 0.55 on the ones it got.
      */
    private[lambda] def detectTask(p: LongPrompt, si: String, decisions: DecisionModel = DecisionModel.Inherit)(using
        Frame
    ): TaskType < LLM =
        val preview = peek(p, 0, 500).value
        val decide =
            if si.nonEmpty then Decider.choose(RequestState(si, preview, previewNote), detectionQuestion, TaskType.values.toSeq)
            else Decider.choose(DocumentState(preview, previewNote), detectionQuestionInDocument, TaskType.values.toSeq)
        AI.withConfig(DecisionModel.configure(decisions))(decide)
    end detectTask

    // Detection wording, in one place with the option descriptions on TaskType.

    /** The detection question when the caller states the request (`systemInstruction`). */
    private[lambda] val detectionQuestion = "What kind of work does `request` ask for?"

    /** The detection question when the request is part of the prompt itself. */
    private[lambda] val detectionQuestionInDocument = "What kind of work does the request in `document_start` ask for?"

    private[lambda] val previewNote = "`document_start` is the first 500 characters of a much longer document that the request is about."

    /** Detection state with the caller's request. Field names are what the questions refer to. */
    private[lambda] case class RequestState(request: String, document_start: String, note: String) derives Schema

    /** Detection state when there is no separate request. */
    private[lambda] case class DocumentState(document_start: String, note: String) derives Schema

    // =========================================================================
    // Layer 3: Recursive executor Φ
    // =========================================================================

    /** Recursive executor Φ — the fixed point of the λ-RLM combinator.
      *
      * Every branch has the same shape: MAP `phiStr` over the SPLIT chunks (in parallel), combine the partial results symbolically (REDUCE,
      * or CROSS for pairwise tasks), then make one typed call at the root.
      *
      * `src` says what `p` is: the caller's document, or partial results combined from it. Every call that reads combined results is told
      * so (see [[evidenceInstruction]]); otherwise the model judges the bare results against the original question and discards them.
      *
      * Termination (Theorem 1): rank r(P) = ⌈log_k(|P|/τ)⌉. SPLIT yields chunks of size ⌈|P|/k⌉ < |P| (k ≥ 2), strictly decreasing rank.
      */
    private[lambda] def phi[A: Schema](p: LongPrompt, params: PlanParams, si: String, src: Input = Input.Source)(using
        Frame
    ): A < (LLM & Async) =
        if p.length <= params.tau then subM[A](p, si, src)
        else
            mapChunks(p, params, si, src).map { parts =>
                val evidence = combine(params.compose, parts)
                // The combined evidence normally fits; if it does not, recurse only while the input strictly shrinks (keeps Theorem 1).
                if evidence.length > params.tau && evidence.length < p.length then phi[A](LongPrompt(evidence), params, si, Input.Evidence)
                else subM[A](LongPrompt(evidence), si, Input.Evidence)
            }

    /** Φ specialised to String partial results, used below the root.
      *
      * Symbolic ops (Concat, Merge, Best, Cross) reduce with no neural cost (C_⊕ = 0, Theorem 2). Synth spends one neural call per internal
      * node, and only when the combined evidence fits the leaf threshold; otherwise it passes the concatenation up.
      */
    private[lambda] def phiStr(p: LongPrompt, params: PlanParams, si: String, src: Input)(using Frame): String < (LLM & Async) =
        if p.length <= params.tau then leaf(p, params.compose, si, src)
        else
            mapChunks(p, params, si, src).map { parts =>
                // Below the root everything stays symbolic: CROSS waits for the root, so its labels are only concatenated here.
                val combined = reduce(params.compose, parts.toIndexedSeq)
                if params.compose == ComposeOp.Synth && combined.length <= params.tau then
                    subM[String](LongPrompt(combined), si, Input.Evidence)
                else combined
            }

    /** MAP: Φ over each SPLIT chunk, as parallel fibers. */
    private def mapChunks(p: LongPrompt, params: PlanParams, si: String, src: Input)(using Frame): Chunk[String] < (LLM & Async) =
        Async.foreach(split(p, params.k))(c => phiStr(LongPrompt(c.value), params, si, src))

    /** Root-level symbolic combination. Pairwise tasks split the partial results back into labels and pair the distinct ones (CROSS); every
      * other op is REDUCE.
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

    /** What a neural call is reading: a slice of the caller's document, or partial results combined from it. */
    private[lambda] enum Input derives CanEqual:
        case Source, Evidence

    /** A Search leaf's answer. `found = false` marks a chunk without the answer, so Best can drop it by a flag instead of guessing from
      * length: a chunk that lacks the answer tends to say so at length, and longest-wins would pick that over the real answer.
      */
    case class Finding(found: Boolean, answer: String) derives Schema

    /** One leaf of Φ, as a partial-result string. Search leaves answer with a [[Finding]]; a non-answer becomes "", which Best skips. */
    private[lambda] def leaf(p: LongPrompt, op: ComposeOp, si: String, src: Input)(using Frame): String < LLM =
        if op == ComposeOp.Best then subM[Finding](p, findingInstruction(si), src).map(findingText)
        else subM[String](p, si, src)

    /** The partial result a Finding contributes: its answer when found, otherwise nothing. */
    private[lambda] def findingText(f: Finding): String =
        if f.found then f.answer.trim else ""

    private[lambda] def findingInstruction(si: String): String =
        val task = if si.nonEmpty then si else "Answer the question asked in the text."
        s"""$task
           |
           |Set `found` to true only if this text contains the answer, and put the answer in `answer`.
           |If it does not, set `found` to false and leave `answer` empty.""".stripMargin
    end findingInstruction

    /** The system message for a call that reads combined partial results instead of the document.
      *
      * Without it the model judges the results against the original question as if they were the source, and a bare answer like
      * "7319-ALPHA" "does not mention" what was asked (issue #1).
      */
    private[lambda] def evidenceInstruction(si: String): String =
        val task = if si.nonEmpty then si else "Answer the question the partial results were extracted for."
        s"""You are combining partial results. A long document was split into consecutive chunks, each chunk was read
           |independently for the task below, and the input you receive holds what those readings produced (blank results
           |and chunks that found nothing are omitted). The original document is not available to you.
           |
           |Treat the partial results as reliable findings from the document. Answer the task using them; do not reject
           |them because they lack surrounding context. Wherever the task says "this text", "this log", "the document" or
           |similar, it means the original document, not the partial results: if a partial result answers the task, the
           |document contains that answer.
           |
           |Task: $task""".stripMargin
    end evidenceInstruction

    /** sub_M: one bounded generation on a fresh instance. */
    private[lambda] def subM[A: Schema](p: LongPrompt, si: String, src: Input = Input.Source)(using Frame): A < LLM =
        val system = src match
            case Input.Source   => si
            case Input.Evidence => evidenceInstruction(si)
        oneShot { ai =>
            val instruct = if system.nonEmpty then ai.systemMessage(system) else Kyo.unit
            instruct.andThen(ai.userMessage(p.value)).andThen(ai.gen[A])
        }
    end subM

    /** Run `f` on a fresh AI instance and discard its conversation afterwards, as `AI.gen` does for one-shots. */
    private def oneShot[A](f: AI => A < LLM)(using Frame): A < LLM =
        AI.initWith(ai => f(ai).map(r => ai.reset.andThen(r)))

end LambdaRLM
