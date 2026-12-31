# Poker AIs vs. Slumbot

The second match stopped during a safety check. The last checkpoints recorded 15,796 hands and two missing slots out of 57,600 planned. The rules require a complete match, so we withheld the score.

[Slumbot](https://www.slumbot.com/) is a public poker bot that won the 2018 Annual Computer Poker Competition. Each team played it separately. RiverRat studied Slumbot’s past bets. The browser [playground](https://phyous.github.io/river-rat-poker/play.html) runs a shorter search than the research engine and has no separate measured win rate.

## Match record

The [first attempt](slumbot-plan.md) ended without a completion record. Its last periodic checkpoints covered 15,210 of 57,600 scheduled hands. We withheld that score and excluded every hand from the [new match](slumbot-plan-2.md). See the [machine-readable summary](slumbot.json).

The second plan called for 48 sessions of 1,200 hands. Players alternate seats and start each hand with 20,000 chips at blinds of 50 and 100. There is no rake. The main score averages the net payout across every legal way to finish a called all-in before the river. Other hands keep their actual payouts. The raw return counts chips as dealt.

## Published comparisons

The unit is big blinds per 100 hands (bb/100). Divide milli-big-blinds per game by ten to get bb/100. At RiverRat’s table one big blind equals 100 chips. The leaderboard’s chip view applies that stake to every rate.

| Engine | Hands | bb/100 | Uncertainty | All-in treatment |
|---|---:|---:|---|---|
| [GTO Wizard Dynamic](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 152,110 | +19.4 | 95% interval +11.2 to +27.6 | Adjusted |
| [GTO Wizard Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 151,650 | +13.1 | 95% interval +4.5 to +21.6 | Adjusted |
| [Supremus](https://arxiv.org/abs/2007.10442) | 150,000 | +17.6 | Approximate 95% interval +9.0 to +26.2 | Unspecified |
| [ReBeL](https://arxiv.org/abs/2007.13544) | Unstated | +4.5 | ±0.5, one standard deviation | Unspecified |

- [Dynamic](https://blog.gtowizard.com/content/2026/03/image-379.png) and [Complex](https://blog.gtowizard.com/content/2026/03/image-377.png) are two GTO Wizard configurations. The leaderboard uses Dynamic, the best reported trial under a seven-second move limit. Selection can inflate an estimate.
- [Supremus, section 4.4](https://arxiv.org/pdf/2007.10442#page=8) reports 2,637,277 chips in 150,000 hands and 176 ± 44 milli-big-blinds per game. The paper defines ± as a standard error. We estimated the interval using 17.6 ± 1.96 × 4.4. The authors explain the adjustment for another match and leave the method here unclear.
- [ReBeL, Table 1](https://arxiv.org/pdf/2007.13544#page=9) gives 45 ± 5 milli-big-blinds per game and labels the spread one standard deviation. The 7,500 hands elsewhere in the paper refer to a human opponent.

Preparation, match dates, service versions, time limits and scoring can vary. These averages describe results against Slumbot. They cannot establish who would win a direct match.
