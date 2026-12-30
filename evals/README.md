# RiverRat against Slumbot

RiverRat is playing a fixed match of **57,600 hands** against Slumbot. We’ll publish the result after the audit.

Read the [preregistered plan](slumbot-plan.md) and the [machine-readable summary](slumbot.json). We set the strategy, sample size, scoring method and stopping rules before the first deal. RiverRat uses patterns learned from earlier Slumbot games. This measures performance against a familiar opponent.

## Match setup

The match uses 48 sessions of 1,200 hands. Each player starts each hand with 20,000 chips at blinds of 50 and 100. The seats alternate. RiverRat’s main score averages over every legal way to finish the board after a called all-in before the river. All other hands keep the actual payout. We’ll also report the raw result.

Each entry below comes from its own published study. Scores are big blinds won per 100 hands. The adjusted and raw results use separate tables so you can compare like with like.

## Published comparisons

### All-in adjusted

| Player | Hands | bb/100 | Approximate 95% interval |
|---|---:|---:|---:|
| [GTO Wizard Dynamic](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 152,110 | +19.4 | +11.2 to +27.6 |
| [GTO Wizard Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 151,650 | +13.1 | +4.5 to +21.6 |

### Raw

| Player | Hands | bb/100 | Approximate 95% interval |
|---|---:|---:|---:|
| [Supremus](https://arxiv.org/abs/2007.10442) | 150,000 | +17.6 | +8.98 to +26.22 |

Each player faced Slumbot in a separate match. Preparation, opponent versions, dates, thinking time and scoring details may differ. No pair of players in these comparisons played each other.

- GTO Wizard’s [Dynamic](https://blog.gtowizard.com/content/2026/03/image-379.png) and [Complex](https://blog.gtowizard.com/content/2026/03/image-377.png) graphs give exact hand counts. We use the rounded scores and intervals from the [benchmark report](https://blog.gtowizard.com/dynamic-sizing-benchmarks/). The graphs label the scores as all-in adjusted. Dynamic was the best trial in the report.
- [Supremus, section 4.4](https://arxiv.org/abs/2007.10442) reports 2,637,277 chips won in 150,000 hands. The paper gives 176 ± 44 milli-big-blinds per game. Taking 44 as the standard error gives an approximate 95% interval of 17.6 ± 1.96 × 4.4 bb/100.

The benchmark uses the native research engine. The [playground](https://phyous.github.io/river-rat-poker/play.html) runs RiverRat in your browser. Its win rate has not been measured separately.
