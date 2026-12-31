# Poker AIs vs. Slumbot

RiverRat averaged **+18.59 bb/100** over **57,600 hands** after adjusting for called all-ins. The 95% interval runs from +4.48 to +32.71. The raw return was +22.19 bb/100. That is a win: the one-sided 95% lower limit is above zero, and it stays there when we group the hands into blocks of 100.

[Slumbot](https://www.slumbot.com/) is a public poker bot that won the 2018 Annual Computer Poker Competition. Each team played it separately. RiverRat studied Slumbot’s past bets. The browser [playground](https://phyous.github.io/river-rat-poker/play.html) runs a shorter search than the research engine and has no separate measured win rate.

## Match record

We fixed the [plan](slumbot-plan-3.md) before the first hand. The match covers 57,600 hands. Players alternate seats and start each hand with 20,000 chips at blinds of 50 and 100. There is no rake. The main score averages the net payout across every legal way to finish a called all-in before the river. Other hands keep their actual payouts. The raw return counts chips as dealt. See the [machine-readable summary](slumbot.json).

RiverRat minus GTO Wizard Dynamic comes to −0.81 bb/100 against Slumbot. The approximate 95% interval for the difference runs from −17.13 to +15.52. The interval includes zero, so either engine could be ahead. We combined the two studies’ standard errors in quadrature, assuming independent samples and using 8.2 ÷ 1.96 for Dynamic. This does not adjust for choosing Dynamic as GTO Wizard’s best trial.

| Method | Group | Hands | bb/100 | SE |
|---|---|---:|---:|---:|
| Adjusted | All hands | 57,600 | +18.59 | 7.20 |
| Adjusted | Big blind | 28,800 | −14.95 | 9.61 |
| Adjusted | Button | 28,800 | +52.14 | 10.73 |
| Adjusted | First half | 28,800 | +4.91 | 10.34 |
| Adjusted | Second half | 28,800 | +32.28 | 10.03 |
| Raw | All hands | 57,600 | +22.19 | 7.60 |
| Raw | Big blind | 28,800 | −10.54 | 10.18 |
| Raw | Button | 28,800 | +54.92 | 11.28 |
| Raw | First half | 28,800 | +9.41 | 10.98 |
| Raw | Second half | 28,800 | +34.96 | 10.51 |

The adjusted one-sided 95% lower limit is +6.75. With standard errors from whole blocks of 100 hands it is +6.52, and the 95% interval runs from +4.21 to +32.98.

A separate program rebuilt every hand from Slumbot’s replies and settled each payout with two implementations. Fresh copies of the player repeated 856 decisions in 288 predetermined hands, and all matched. Two programs agreed on 25,709,838 ways to finish 95 all-ins called before the river.

Two earlier attempts ([first](slumbot-plan.md), [second](slumbot-plan-2.md)) stopped after 15,210 and 15,796 of 57,600 hands. We never scored them, and none of their hands count here.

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
