// λ-RLM (Roy et al., arXiv:2603.20105) on upstream kyo-ai.
//
// Kyo 1.0.0-RC7 is built with Scala 3.9.0 at `-release 25`, so this build needs Scala 3.9.x and a JDK >= 25.

val kyoVersion       = "1.0.0-RC7"
val scalaTestVersion = "3.2.19"

ThisBuild / scalaVersion := "3.9.0"
ThisBuild / organization := "io.github.vwulf"
ThisBuild / version      := "0.1.0-SNAPSHOT"

lazy val root = project
    .in(file("."))
    .settings(
        name := "kyo-lambda-rlm",
        scalacOptions ++= Seq(
            "-encoding",
            "utf8",
            "-feature",
            "-unchecked",
            "-deprecation",
            "-Wvalue-discard",
            "-language:strictEquality",
            "-release",
            "25"
        ),
        libraryDependencies ++= Seq(
            "io.getkyo"     %% "kyo-ai"    % kyoVersion,
            "org.scalatest" %% "scalatest" % scalaTestVersion % Test
        ),
        Test / fork := true,
        Compile / run / fork := true
    )
