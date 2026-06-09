# Context-Aware Toxicity Detection in Multiplayer Game Chat

Chat moderation for multiplayer games that classifies each message together with
the messages that came before it, rather than on its own.

## Overview

Most toxicity detectors look at one message at a time. In game chat that throws
away useful information: a line like "nice job" can be friendly or sarcastic
depending on what came before it. This project detects toxic behaviour in Dota 2
lobby chat (the CONDA dataset) by classifying each message together with its
preceding messages, and measures whether that context actually improves
detection, particularly of implicit toxicity.

It is one system with two configurations, selected by the context window size `N`:

| Configuration | What the model sees | Role |
|---|---|---|
| Context-aware (`N > 0`) | the message plus the preceding `N` messages in its lobby | the system under test |
| Context-blind (`N = 0`) | the message only | the baseline |

Because the baseline is the same model run with `N = 0`, any difference in
results can be put down to the context alone.

