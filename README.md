# kyo-lambda-rlm

> **Experimental.** This is an independent, experimental reproduction of the λ-RLM paper, using [Kyo](https://github.com/getkyo/kyo) and its `kyo-ai` module as the baseline language instead of the paper's Python. It is not affiliated with the paper's authors or the Kyo maintainers, it has not been validated against the paper's benchmarks, and its APIs may change at any time.

**Paper:** Roy, Tutunov, Ji, Zimmer, Bou-Ammar — *The Y-Combinator for LLMs: Solving Long-Context Rot with λ-Calculus* (2026), [arXiv:2603.20105](https://arxiv.org/abs/2603.20105). Reference implementation: [lambda-calculus-LLM/lambda-RLM](https://github.com/lambda-calculus-LLM/lambda-RLM).

## What it is

λ-RLM answers questions over documents longer than a model's context window by replacing an open-ended REPL loop with a fixed recursion: split the prompt, solve the pieces, combine the partial results, and only call the model at the leaves and the root. This project rebuilds that control structure in Scala 3 on Kyo's algebraic effects, so the paper's separation between layers is checked by the compiler rather than kept by convention:

| Layer | In the paper | Here |
|---|---|---|
| Symbolic combinators (SPLIT, PEEK, REDUCE, CROSS) | pre-verified Python functions | pure functions, no effects in their types |
| Planner (k, τ, depth) | closed-form math | a pure `PlanParams` value, computed before any call |
| Neural oracle | only at the leaves | the only code typed `< LLM` |

The MAP step runs its branches as parallel fibers, each on a fresh `kyo-ai` conversation, and task detection is a typed `Decider` choice that can be calibrated through TypeSafe AI's Jev. See [DESIGN.md](DESIGN.md) for the reasoning, the categorical picture, and how each theorem maps onto the code.

## Status

- Builds on the published `kyo-ai` 1.0.0-RC7; the combinator and planner tests pass.
- The end-to-end demo (a needle hidden in a ~100K-character log) runs against Anthropic models and the Claude Code CLI.
- Local Liquid AI LFM2.5 models can be served and selected, but their typed (structured) leaf results do not complete through llama-server on the released `kyo-ai`. A fix is merged in the [vwulf/kyo](https://github.com/vwulf/kyo) fork and is not in a Kyo release.
- Not done: reproducing the paper's benchmark numbers, cost metering, and a proper evaluation harness.

## Build and run

Kyo 1.0.0-RC7 targets Scala 3.9.0 at `-release 25`, so you need **JDK 25 or newer** and sbt.

```sh
sbt -java-home <path-to-jdk-25> test
```

With Nix: `export JAVA_HOME=$(nix build --no-link --print-out-paths nixpkgs#temurin-bin-25)`.

The demo picks a provider from the environment (`ANTHROPIC_API_KEY`, else the `claude` CLI):

```sh
sbt -java-home <path-to-jdk-25> "runMain rlmdemo.Demo"
```

Its knobs (`RLM_WINDOW`, `RLM_LINES`, `RLM_QUESTION`, `RLM_DEBUG`, `RLM_DECIDER`, `RLM_PROVIDER`) are documented at the top of [`Demo.scala`](src/main/scala/rlmdemo/Demo.scala). For local Liquid models, see [`scripts/liquid.sh`](scripts/liquid.sh).

## Layout

```
src/main/scala/kyo/lambda/Combinators.scala   Layer 1: pure combinators, task taxonomy, planner
src/main/scala/kyo/lambda/LambdaRLM.scala     Layers 2–3: task detection and the recursive executor Φ
src/main/scala/kyo/lambda/DecisionModel.scala which model makes the task-detection decision (completion model or Jev)
src/main/scala/kyo/lambda/Liquid.scala        local Liquid AI LFM2.5 provider configs
src/main/scala/rlmdemo/Demo.scala             end-to-end demo
src/test/scala/kyo/lambda/                    combinator, theorem, decision-model and provider tests
scripts/                                      Liquid model server, Jev detection probe
DESIGN.md                                     design document
```

## License

Apache License 2.0; see [LICENSE](LICENSE). Kyo itself is also Apache-2.0.
