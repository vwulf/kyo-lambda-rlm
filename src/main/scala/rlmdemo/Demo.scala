package rlmdemo

import kyo.*
import kyo.lambda.*
import kyo.ai.Config

/** End-to-end λ-RLM smoke run: hide one fact in a long synthetic log and ask for it.
  *
  * Provider: Anthropic (Haiku) when `ANTHROPIC_API_KEY` is set, otherwise the `claude` CLI via kyo-ai's ClaudeCode provider (uses your
  * Claude Code login; `claude` must be on PATH).
  *
  * The model's context window is capped (default 20K tokens, override with `RLM_WINDOW`) so that a ~100K-character document actually
  * recurses: τ = (window − 8192) × 3 chars. Document size is `RLM_LINES` lines (default 1200, ~100K chars).
  */
object Demo extends KyoApp:

    private def env(key: String, default: Int): Int =
        sys.env.get(key).flatMap(_.toIntOption).getOrElse(default)

    private val window = env("RLM_WINDOW", 20000)
    private val lines  = env("RLM_LINES", 1200)
    private val needle = "The vault access code is 7319-ALPHA."

    private val subsystems = Vector("cooling", "telemetry", "power-bus", "hydraulics", "navigation", "comms", "storage")

    private val document: String =
        val needleAt = (lines * 0.65).toInt
        (0 until lines).map { i =>
            if i == needleAt then f"Log entry $i%05d: security note. $needle"
            else f"Log entry $i%05d: routine check on ${subsystems(i % subsystems.size)} subsystem completed without incident."
        }.mkString("\n")
    end document

    private val question = sys.env.getOrElse(
        "RLM_QUESTION",
        "What is the vault access code mentioned in this log? If this text does not mention a vault access code, reply with an empty string."
    )

    private val baseConfig: Config =
        if sys.env.contains("ANTHROPIC_API_KEY") then Config.Anthropic.haiku_4_5 else Config.ClaudeCode.haiku

    private val config: Config =
        baseConfig.model(
            baseConfig.provider,
            baseConfig.modelName,
            window,
            baseConfig.modelOutputMaximum,
            baseConfig.modelReasoning,
            baseConfig.modelAcceptsTemperature,
            baseConfig.modelAcceptsImages
        )

    /** Same shape as LambdaRLM.subM: system message + user message + gen[String] on a fresh instance. */
    private def leaf(text: String)(using Frame): String < LLM =
        AI.initWith(ai => ai.systemMessage(question).andThen(ai.userMessage(text)).andThen(ai.gen[String]))

    private def debugLeaves(plan: PlanParams)(using Frame) =
        val quarters = Combinators.split(LongPrompt(document), 4)
        Kyo.foreachDiscard(quarters.zipWithIndex) { (c, i) =>
            LLM.run(config)(leaf(c.value)).map { out =>
                Console.printLine(s"  leaf $i (${c.length} chars, has needle=${c.value.contains("7319")}): ${pprint(out)}")
            }
        }.andThen(LLM.run(config)(leaf("7319-ALPHA"))).map(out => Console.printLine(s"  root on evidence \"7319-ALPHA\": ${pprint(out)}"))
    end debugLeaves

    private def pprint(s: String): String = "\"" + s.replace("\n", "\\n").take(200) + "\""

    run {
        for
            _      <- Console.printLine(s"provider: ${config.provider.name} / ${config.modelName}  (context window capped at $window tokens)")
            _      <- Console.printLine(s"document: ${document.length} chars, $lines lines, needle at line ${(lines * 0.65).toInt}")
            plan   <- LLM.run(config)(LambdaRLM.planFor(document.length, TaskType.Search))
            _      <- Console.printLine(s"plan (if Search): k=${plan.k} τ=${plan.tau} depth=${plan.depth} compose=${plan.compose} leaves=${plan.totalCalls - 1}")
            _      <- if sys.env.contains("RLM_DEBUG") then debugLeaves(plan) else Kyo.unit
            start  <- Clock.nowMonotonic
            answer <- LLM.run(config)(LambdaRLM.run[String](document, question))
            end    <- Clock.nowMonotonic
            _      <- Console.printLine(s"answer: ${answer.trim}")
            _      <- Console.printLine(s"elapsed: ${(end.toMillis - start.toMillis) / 1000.0}s")
            _      <- Console.printLine(if answer.contains("7319-ALPHA") then "RESULT: needle found ✓" else "RESULT: needle NOT found ✗")
        yield ()
    }

end Demo
