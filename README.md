# RiverRat

[Play a hand](https://phyous.github.io/river-rat-poker/play.html) · [See the model card](https://phyous.github.io/river-rat-poker/) · [Compare scores](https://phyous.github.io/river-rat-poker/#benchmarks)

RiverRat is a poker AI that plays one-on-one no-limit Texas hold’em. It specializes in beating [Slumbot](https://www.slumbot.com/), a public poker bot used to test other engines. Play in your browser and open **What it was thinking** after a hand to see how often RiverRat would choose each move.

## How it scores against Slumbot

RiverRat earned **+21.0 bb/100 over 100,000 hands**, the highest reported score in this comparison.

| Poker AI | Big blinds won per 100 hands | 95% interval |
|---|---:|---:|
| **RiverRat** | **+21.0** | **+18.76 to +23.25** |
| [GTO Wizard Dynamic](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | +19.4 | +11.2 to +27.6 |
| [Supremus](https://arxiv.org/abs/2007.10442) | +17.6 | +8.98 to +26.22 |
| [GTO Wizard Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | +13.1 | +4.5 to +21.6 |

The big blind is a forced bet that sets the stakes. At 100 chips per big blind, **+21 bb/100** means winning 2,100 chips per 100 hands on average. RiverRat’s score adjusts for luck. Its raw score was +13.64.

Each engine played Slumbot separately. The 1.6 bb/100 gap between the top two scores is small enough that either player could have the edge. [See the match details and uncertainty](evals/README.md).

## How it plays

Three neural networks learn from self-play how future bets affect a hand’s value. We also studied about 76,000 Slumbot hands and its author’s public code. RiverRat uses those patterns to estimate what an opponent might hold. A Rust solver compares moves and possible replies as you play.

**What happens when predictions disagree?** In the final betting round, RiverRat considers three forecasts of Slumbot’s response. It plans for the least favorable one for each possible opposing hand. That keeps an optimistic forecast from making a risky bluff look too good.

[Try an example](https://phyous.github.io/river-rat-poker/#how) · [Run the playground locally](site/README.md) · [Explore self-play training](train/README.md)
