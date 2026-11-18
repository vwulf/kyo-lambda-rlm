package kyo.lambda

import kyo.*
import org.scalatest.freespec.AnyFreeSpec
import org.scalatest.matchers.should.Matchers

class LiquidTest extends AnyFreeSpec with Matchers:

    "Liquid provider" - {

        "names each script model" in {
            Liquid.byName("lfm2.5-1.2b").map(_.modelName) shouldBe Present("LFM2.5-1.2B-Instruct")
            Liquid.byName(" LFM2.5-1.2B-Instruct ").map(_.modelName) shouldBe Present("LFM2.5-1.2B-Instruct")
            Liquid.byName("lfm2.5-8b-a1b").map(_.modelName) shouldBe Present("LFM2.5-8B-A1B")
            Liquid.byName("lfm9").isEmpty shouldBe true
        }

        "points at the local llama-server and carries a placeholder key" in {
            val c = Liquid.default
            c.apiUrl should startWith("http://127.0.0.1:8080")
            c.apiKey.isDefined shouldBe true
            c.provider.name shouldBe Liquid.name
        }

        "sends an explicit output ceiling (a runaway tool-call string otherwise runs to the timeout)" in {
            Liquid.default.maxTokens shouldBe Present(512)
        }

        "fits λ-RLM's leaf threshold inside LFM2's 32K window" in {
            LambdaRLM.leafThreshold(Liquid.default.modelContextWindow) shouldBe (32768 - LambdaRLM.reservedTokens) * LambdaRLM.charsPerToken
        }
    }

end LiquidTest
