package kyo.lambda

import kyo.*
import kyo.ai.Config
import kyo.ai.Config.*
import kyo.ai.completion.Completion

/** Liquid AI's LFM2.5 models, served locally by llama.cpp's `llama-server` (see `scripts/liquid.sh`), as a kyo-ai completion provider.
  *
  * `llama-server` speaks the OpenAI `/chat/completions` wire, so this reuses kyo-ai's OpenAI completion. The server serves whichever model
  * it was started with; `modelName` here is a label, not a router key.
  *
  * LIMITATION (llama.cpp b12084, unchanged on master as of 2026-11-18): kyo-ai's structured output is a forced tool call (`tool_choice:
  * "required"`), and llama.cpp's LFM2/LFM2.5 grammar for `required` still admits free text before the call (`content(until
  * <|tool_call_start|>) + tool_calls`). Short prompts get a tool call; λ-RLM's leaf-sized prompts (1-5K tokens) got prose until the token
  * ceiling in 0 of 8 tries with LFM2.5-1.2B-Instruct and 0 of 4 with LFM2.5-8B-A1B. Plain chat completions (no tools) work; through kyo-ai
  * every `gen`, `gen[String]` included, is a forced tool call and inherits this.
  *
  * Base URL: `LIQUID_BASE_URL`, default `http://127.0.0.1:8080/v1`. The server takes no key, but kyo-ai's OpenAI wire requires one, so the
  * entries carry a placeholder (`LIQUID_API_KEY` overrides it, for a server started with `--api-key`).
  *
  * Wire declarations, probed against llama-server b12084: the output ceiling is read from `max_tokens` (`max_completion_tokens` too); the
  * Instruct models have no reasoning mode to switch off.
  */
case object Liquid
    extends Provider(
        "Liquid (llama.cpp)",
        sys.env.getOrElse("LIQUID_BASE_URL", "http://127.0.0.1:8080/v1"),
        "LIQUID_API_KEY",
        Completion.openAI,
        OutputTokensParam.MaxTokens,
        ReasoningOff.Omit
    ):

    private def entry(name: String): Config =
        catalog(
            this,
            name,
            // LFM2.5's trained context, and the -c the script starts the server with (LIQUID_CTX); a smaller -c needs the same cap here.
            contextWindow = 32768,
            // llama-server bounds output only by the context window, so no real ceiling is known; kyo-ai sends none for Unverified.
            outputMaximum = OutputMaximum.Unverified(4096),
            ReasoningEncoding.Unavailable,
            acceptsTemperature = true,
            acceptsImages = false
        ).apiKey(sys.env.getOrElse("LIQUID_API_KEY", "llama-server"))
            // Under the tool-call grammar a small model can run a string field on until the timeout (measured: ~5,850 tokens in
            // 2 minutes on one leaf). λ-RLM's leaves and root answer briefly, so send an explicit ceiling.
            .maxTokens(512)
            // Liquid's recommended sampling temperature for LFM2-family models.
            .temperature(0.3)

    /** LFM2.5-1.2B-Instruct. Its GGUF embeds the tool-capable template llama.cpp's LFM2.5 parser recognises; the original LFM2 GGUFs embed
      * a bare ChatML template with no tool section, so the model never sees its tools, and they are not listed.
      */
    val lfm2_5_1_2b: Config = entry("LFM2.5-1.2B-Instruct")

    /** LFM2.5-8B-A1B: mixture of experts, ~1B active parameters, 4.8 GiB at Q4_K_M. */
    val lfm2_5_8b_a1b: Config = entry("LFM2.5-8B-A1B")

    def default: Config = lfm2_5_1_2b

    private[kyo] val entries: Chunk[Config] = Chunk(lfm2_5_1_2b, lfm2_5_8b_a1b)

    /** The entry for a `scripts/liquid.sh` model name (`lfm2.5-1.2b`, `lfm2.5-8b-a1b`) or its model name. */
    def byName(name: String): Maybe[Config] =
        val n = name.trim.toLowerCase
        entries.find(e => e.modelName.equalsIgnoreCase(n) || e.modelName.toLowerCase.stripSuffix("-instruct") == n).fold(Absent)(Present(_))

end Liquid
