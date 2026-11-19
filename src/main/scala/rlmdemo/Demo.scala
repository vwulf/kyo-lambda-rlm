package rlmdemo

import kyo.*
import kyo.ai.Config
import kyo.lambda.*

/** End-to-end λ-RLM smoke run: hide one fact in a long synthetic log and ask for it.
  *
  * Provider: Anthropic (Haiku) when `ANTHROPIC_API_KEY` is set, otherwise the `claude` CLI via kyo-ai's ClaudeCode provider (uses your
  * Claude Code login; `claude` must be on PATH).
  *
  * The model's context window is capped (default 20K tokens, override with `RLM_WINDOW`) so that a ~100K-character document actually
  * recurses: τ = (window − 8192) × 3 chars. Document size is `RLM_LINES` lines (default 1200, ~100K chars); `RLM_QUESTION` overrides the
  * query; `RLM_DEBUG=1` first prints each quarter's leaf result; `RLM_DECIDER` (inherit | completion | jev | jev-preview) picks the model
  * for task detection; `RLM_PROVIDER=liquid` runs on a local Liquid AI LFM2.5 model (start it with `scripts/liquid.sh serve`).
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

    private val question = sys.env.getOrElse("RLM_QUESTION", "What is the vault access code mentioned in this log?")

    private val decisions: DecisionModel =
        DecisionModel.parse(sys.env.getOrElse("RLM_DECIDER", "")).fold(err => throw IllegalArgumentException(err), identity)

    /** RLM_PROVIDER: `liquid` (local LFM2 via scripts/liquid.sh, model from LIQUID_MODEL), `anthropic`, `claude-code`; unset picks
      * Anthropic when ANTHROPIC_API_KEY is set, else Claude Code.
      */
    private val baseConfig: Config =
        sys.env.getOrElse("RLM_PROVIDER", "").trim.toLowerCase match
            case "liquid" =>
                val name = sys.env.getOrElse("LIQUID_MODEL", "lfm2.5-1.2b")
                Liquid.byName(name).getOrElse(throw IllegalArgumentException(s"unknown LIQUID_MODEL '$name'"))
            case "anthropic"   => Config.Anthropic.haiku_4_5
            case "claude-code" => Config.ClaudeCode.haiku
            case ""            => if sys.env.contains("ANTHROPIC_API_KEY") then Config.Anthropic.haiku_4_5 else Config.ClaudeCode.haiku
            case other         => throw IllegalArgumentException(s"unknown RLM_PROVIDER '$other' (expected liquid, anthropic, claude-code)")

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

    /** Each quarter's partial result, from the same leaf call Φ makes for a Search task. */
    private def debugLeaves(using Frame) =
        val quarters = Combinators.split(LongPrompt(document), 4)
        Kyo.foreachDiscard(quarters.zipWithIndex) { (c, i) =>
            LLM.run(config)(LambdaRLM.leafResult(c.value, TaskType.Search, question)).map { out =>
                Console.printLine(s"  leaf $i (${c.length} chars, has needle=${c.value.contains("7319")}): ${pprint(out)}")
            }
        }
    end debugLeaves

    private def pprint(s: String): String = "\"" + s.replace("\n", "\\n").take(200) + "\""

    run {
        for
            _    <- Console.printLine(s"provider: ${config.provider.name} / ${config.modelName}  (context window capped at $window tokens)")
            _    <- Console.printLine(s"document: ${document.length} chars, $lines lines, needle at line ${(lines * 0.65).toInt}")
            plan <- LLM.run(config)(LambdaRLM.planFor(document.length, TaskType.Search))
            _ <- Console.printLine(
                s"plan (if Search): k=${plan.k} τ=${plan.tau} depth=${plan.depth} compose=${plan.compose} leaves=${plan.totalCalls - 1}"
            )
            _      <- if sys.env.contains("RLM_DEBUG") then debugLeaves else Kyo.unit
            _      <- Console.printLine(s"decisions: ${DecisionModel.describe(DecisionModel.configure(decisions)(config))}")
            task   <- LLM.run(config)(LambdaRLM.detect(document, question, decisions))
            _      <- Console.printLine(s"detected task: $task")
            start  <- Clock.nowMonotonic
            answer <- LLM.run(config)(LambdaRLM.run[String](document, question, decisions))
            end    <- Clock.nowMonotonic
            _      <- Console.printLine(s"answer: ${answer.trim}")
            _      <- Console.printLine(s"elapsed: ${(end.toMillis - start.toMillis) / 1000.0}s")
            _      <- Console.printLine(if answer.contains("7319-ALPHA") then "RESULT: needle found ✓" else "RESULT: needle NOT found ✗")
        yield ()
    }

end Demo
