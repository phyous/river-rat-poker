# RiverRat

[Play a hand](https://phyous.github.io/river-rat-poker/play.html) · [See the model card](https://phyous.github.io/river-rat-poker/) · [Compare scores](https://phyous.github.io/river-rat-poker/#benchmarks)

RiverRat is a poker AI that plays one-on-one no-limit Texas hold’em. It specializes in beating [Slumbot](https://www.slumbot.com/), a public poker bot used to test other engines. Play in your browser and open **What it was thinking** after a hand to see how often RiverRat would choose each move.

## Against Slumbot

RiverRat averaged **+19.55 bb/100** over **152,100 hands** in two matches after adjusting for called all-ins. The 95% interval runs from +10.86 to +28.24. The raw return was +20.90 bb/100. That is a win: the one-sided 95% lower limit is above zero, and it stays there when we group the hands into blocks of 100.

[Match details and published comparisons](evals/README.md) · Plans for the [first](evals/slumbot-plan-3.md) and [second](evals/slumbot-plan-4.md) match

## How it plays

RiverRat learns from self-play. Three neural networks estimate how later bets affect the value of a hand. It also studies Slumbot’s past bets to estimate which hands might lead to a particular move. A Rust solver uses those estimates to compare possible bets and replies.

[Try an example](https://phyous.github.io/river-rat-poker/#how) · [Run the playground locally](site/README.md) · [Explore self-play training](train/README.md)
