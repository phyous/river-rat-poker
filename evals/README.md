# How we measured River Rat

For a poker player, winning a single hand says little about skill. The tests below cover thousands of hands and report uncertainty. A score of +5 bb/100 means an average profit of five big blinds every 100 hands. The players start each heads-up hand with 200 big blinds apiece.

## Does reading bets better win more chips?

We compared each new strategy with Balanced G4 against the same opponent. Each strategy played the same 2,048 deals from both seats, giving 4,096 hands per strategy and opponent. Each deal and its mirror count as one independent observation. All scores use raw chip returns in bb/100. In these two-player games every chip gained by one player is lost by the other.

| Opponent | Balanced G4 (95% interval) | New strategy (95% interval) | Paired gain (95% interval) |
|---|---:|---:|---:|
| [River R-NaD v3 45B](https://github.com/protortyp/river) | −4.64 (−37.63 to +28.34) | +10.02 (−24.10 to +44.15) | +14.67 (−14.88 to +44.21) |
| [Lynx-5t@1, greedy](https://github.com/jakobfigur/lynx-poker) | +18.51 (−16.15 to +53.16) | +32.10 (+0.35 to +63.85) | +13.59 (−9.72 to +36.91) |
| [Parciver CPU blueprint-v1](https://github.com/hareshjoven/parciver-poker/releases/tag/blueprint-v1) | +32.48 (−2.97 to +67.93) | +56.96 (+16.04 to +97.88) | +24.48 (−17.90 to +66.87) |

[River and Lynx](river-and-lynx.json) each faced a different version trained on the other two bots. Their paired intervals account for both comparisons together using a Bonferroni correction. [Parciver](parciver.json) faced the fixed **Population** model presented here. It played its published strategy without search. It supplied no training hands, though we had tested against it previously. Two fallback decisions for unusual bets counted in the match.

We calculated differences before rounding and estimated their uncertainty from the differences on each deal. All three intervals for the gain include zero. These development matches leave open whether the change reliably increases winnings. The [browser player](../engine/population/README.md) runs a smaller search than the native research engine.

## What improved?

We score a forecast by the log probability it gave the cards actually dealt. A higher score means more accurate predictions on average. [Refit the model](../population/README.md) to check the original three training experiments. The matches above used fresh deals.

- [Breakdown by betting sequence](forecast-context.json) shows that hands without a raise contributed about 79% of the initial prediction gain against River.
- [Resampling the training and test deals](forecast-resampling.json) gave better forecasts against Parciver in 509 of 512 draws. This checks the stability of the prediction result. It does not measure winnings.
- [Training timings](flop-timings.json) compare 24 separate fits with tracking 24 averages of a single sequence of weight updates. In two trials on 2,048 examples, mean time fell from 77.29 to 5.49 seconds. The exported models matched byte for byte. A [separate test](repeated-fits.json) of 1,539 repeated fits of the card predictor ran 10.5 to 11.1 times faster with grouped computations. Neither test timed a full poker match.

## How do the Slumbot results compare?

These historical matches used a common opponent. **The Specialist** (FINAL1) studied about 76,000 earlier Slumbot hands and the author’s code before its test. **Balanced** here is the older G3r model. These scores do not apply to Population, G4 or our separate experiment that learns during a match.

| Engine | Hands | Score against Slumbot | Approximate 95% interval |
|---|---:|---:|---:|
| River Rat Specialist | 100,000 | +21.00 | +18.76 to +23.25 |
| [GTO Wizard Dynamic](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 150,000 | +19.4 | +11.2 to +27.6 |
| [Supremus, section 4.4](https://arxiv.org/abs/2007.10442) | 150,000 | +17.6 | +8.98 to +26.22 |
| [GTO Wizard Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | Unconfirmed | +13.1 | +4.5 to +21.6 |
| River Rat Balanced G3r | 18,662 | +7.73 | +4.24 to +11.22 |

The [River Rat results](slumbot.json) use an adjustment to reduce the effect of card luck. Raw scores were +13.64 (+3.02 to +24.26) for the Specialist and +26.00 (+1.67 to +50.34) for G3r. The G3r run ended early and its log lacks hand IDs. The JSON includes hashes of the source records. The original match logs are excluded.

GTO Wizard reported Dynamic as its highest-scoring trial. Supremus reported one standard error, which we multiplied by 1.96 to estimate a 95% interval. Combining uncertainty from both scores gives a Specialist minus Dynamic difference of +1.60 bb/100 (−6.90 to +10.10), assuming independent samples. Opponent versions, time limits, selection and scoring methods may differ. A direct match would be needed to establish which engine wins head-to-head.
