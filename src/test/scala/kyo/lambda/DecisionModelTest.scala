package kyo.lambda

import kyo.ai.Config
import kyo.ai.DeciderConfig
import org.scalatest.freespec.AnyFreeSpec
import org.scalatest.matchers.should.Matchers

class DecisionModelTest extends AnyFreeSpec with Matchers:

    private val base: Config = Config.ClaudeCode.haiku

    private def deciderModel(c: Config): String = c.decider.fold("none")(_.modelName)

    "parse" - {

        "accepts the documented names, case- and space-insensitively" in {
            DecisionModel.parse("jev") shouldBe Right(DecisionModel.Jev)
            DecisionModel.parse(" JEV-LATEST ") shouldBe Right(DecisionModel.Jev)
            DecisionModel.parse("jev-preview") shouldBe Right(DecisionModel.JevPreview)
            DecisionModel.parse("completion") shouldBe Right(DecisionModel.Completion)
            DecisionModel.parse("") shouldBe Right(DecisionModel.Inherit)
            DecisionModel.parse("inherit") shouldBe Right(DecisionModel.Inherit)
        }

        "rejects an unknown name with the valid choices" in {
            DecisionModel.parse("gpt").left.map(_ should include("jev-preview"))
            DecisionModel.parse("gpt").isLeft shouldBe true
        }
    }

    "configure" - {

        "a catalog config has no decider, so Inherit leaves decisions to the completion model" in {
            deciderModel(DecisionModel.configure(DecisionModel.Inherit)(base)) shouldBe "none"
        }

        "Jev routes decisions to TypeSafe jev-latest" in {
            val c = DecisionModel.configure(DecisionModel.Jev)(base)
            deciderModel(c) shouldBe "jev-latest"
            c.decider.fold("")(_.provider.name) shouldBe DeciderConfig.TypeSafe.name
        }

        "JevPreview routes to jev-preview" in {
            deciderModel(DecisionModel.configure(DecisionModel.JevPreview)(base)) shouldBe "jev-preview"
        }

        "Completion clears a decider that was set" in {
            val withJev = DecisionModel.configure(DecisionModel.Jev)(base)
            deciderModel(DecisionModel.configure(DecisionModel.Completion)(withJev)) shouldBe "none"
        }

        "only the decider changes, not the completion model" in {
            DecisionModel.configure(DecisionModel.Jev)(base).modelName shouldBe base.modelName
        }
    }

    "describe" - {

        "names the backend that decides" in {
            DecisionModel.describe(base) should include("completion model")
            DecisionModel.describe(DecisionModel.configure(DecisionModel.Jev)(base)) should include("jev-latest")
        }
    }

end DecisionModelTest
