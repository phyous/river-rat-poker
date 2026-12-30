# RiverRat

[Play a hand](https://phyous.github.io/river-rat-poker/play.html) · [See the model card](https://phyous.github.io/river-rat-poker/) · [Compare scores](https://phyous.github.io/river-rat-poker/#benchmarks)

RiverRat is a poker AI that plays one-on-one no-limit Texas hold’em. It specializes in beating [Slumbot](https://www.slumbot.com/), a public poker bot used to test other engines. Play in your browser and open **What it was thinking** after a hand to see how often RiverRat would choose each move.

## Against Slumbot

RiverRat is playing a fixed match of **57,600 hands** against Slumbot. We’ll publish the result after the audit.

[Match details and published comparisons](evals/README.md) · [Preregistered plan](evals/slumbot-plan.md)

## How it plays

RiverRat learns from self-play. Three neural networks estimate how later bets affect the value of a hand. It also studies Slumbot’s past bets to estimate which hands might lead to a particular move. A Rust solver uses those estimates to compare possible bets and replies.

[Try an example](https://phyous.github.io/river-rat-poker/#how) · [Run the playground locally](site/README.md) · [Explore self-play training](train/README.md)
