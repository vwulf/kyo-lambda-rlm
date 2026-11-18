package kyo.lambda

import kyo.*
import kyo.ai.Config
import kyo.ai.DeciderConfig

/** Which model answers λ-RLM's decisions. Today that is task detection: one `Decider.choose` over the TaskType cases. Completion calls (the
  * leaves and the root) are unaffected.
  *
  * kyo-ai only routes decisions to Jev on its own when the config comes from `Config.default` and `TYPESAFE_API_KEY` is set; a config built
  * from a catalog entry (`Config.Anthropic.haiku_4_5`, `Config.ClaudeCode.haiku`, ...) has no decider. This makes the choice explicit.
  */
enum DecisionModel derives CanEqual:
    /** Keep whatever the surrounding config says: its decider if it has one, else the completion model. */
    case Inherit

    /** The completion provider decides by structured output, with the model's own probability estimates. Clears any decider. */
    case Completion

    /** TypeSafe's Jev (`jev-latest`): a model built for decisions, with calibrated probabilities. Needs `TYPESAFE_API_KEY`. */
    case Jev

    /** TypeSafe's next Jev version (`jev-preview`). Needs `TYPESAFE_API_KEY`. */
    case JevPreview
end DecisionModel

object DecisionModel:

    /** Parse a name as used on the command line or in an environment variable. */
    def parse(name: String): Either[String, DecisionModel] =
        name.trim.toLowerCase match
            case "" | "inherit" | "default" => Right(Inherit)
            case "completion" | "model"     => Right(Completion)
            case "jev" | "jev-latest"       => Right(Jev)
            case "jev-preview"              => Right(JevPreview)
            case other                      => Left(s"unknown decision model '$other' (expected inherit, completion, jev or jev-preview)")

    /** The config this choice turns `config` into. */
    def configure(model: DecisionModel)(config: Config): Config =
        model match
            case Inherit    => config
            case Completion => config.decider(Absent)
            case Jev        => config.decider(DeciderConfig.TypeSafe.jevLatest)
            case JevPreview => config.decider(DeciderConfig.TypeSafe.jevPreview)

    /** A short label for the backend that decides under `config`, for logs. */
    def describe(config: Config): String =
        config.decider.fold(s"completion model (${config.modelName})")(d => s"${d.provider.name} ${d.modelName}")

end DecisionModel
