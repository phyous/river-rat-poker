# RiverRat against Slumbot

RiverRat won **21.0 big blinds per 100 hands** after adjusting for luck. A big blind is a forced bet. With a 100-chip big blind, a score of +21 bb/100 translates to an average gain of 2,100 chips every 100 hands.

## Match setup

We used about 76,000 hands and Slumbot’s published code to learn its betting patterns. We then fixed RiverRat’s strategy and the match length before dealing 100,000 fresh hands. Each player started each hand with 20,000 chips and blinds of 50 and 100. RiverRat played first before the flop in 49,998 hands.

The research engine recorded a raw return of **+13.64 bb/100** (95% interval +3.02 to +24.26). The adjustment reduces the influence of random cards and randomized moves. It gives **+21.00** (95% interval +18.76 to +23.25). The browser uses the same weights and solver settings. Its win rate has not been measured separately.

## Published comparisons

| Engine | Hands against Slumbot | Score in bb/100 | Approximate 95% interval |
|---|---:|---:|---:|
| **RiverRat** | 100,000 | **+21.0** | +18.76 to +23.25 |
| [GTO Wizard Dynamic](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | 150,000 | +19.4 | +11.2 to +27.6 |
| [Supremus, section 4.4](https://arxiv.org/abs/2007.10442) | 150,000 | +17.6 | +8.98 to +26.22 |
| [GTO Wizard Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) | Unconfirmed | +13.1 | +4.5 to +21.6 |

RiverRat has the highest score shown. The difference from GTO Wizard Dynamic is **+1.60 bb/100**, with an approximate 95% interval of **−6.90 to +10.10**. Either engine could be ahead against Slumbot. A tactic that exploits Slumbot’s betting habits may fail against another player.

The studies used separate matches. Opponent versions, thinking time, preparation and scoring methods may differ. GTO Wizard describes Dynamic as the highest-scoring trial in its report. These figures apply to the versions tested.

## Check the numbers

The [match summary](slumbot.json) records RiverRat as `FINAL1_studied`. It includes the raw and adjusted results, standard errors, source hashes and comparisons. The original logs are excluded. We checked card uniqueness, betting legality and chip payouts for all 100,000 hands.

For the gap, we estimate Dynamic’s standard error from its published 95% interval and combine the two standard errors assuming independent samples. Supremus reports a standard error of 4.4 bb/100. We multiply it by 1.96 for the interval shown above.

```python
import json
from math import hypot
from pathlib import Path

data = json.loads(Path("evals/slumbot.json").read_text())
rat = data["river_rat"]["FINAL1_studied"]["adjusted"]
wizard = data["reported"]["wizard_dynamic"]
gap = rat["mean"] - wizard["mean"]
margin = 1.96 * hypot(rat["se"], wizard["se"])
print(round(gap, 2), round(gap - margin, 2), round(gap + margin, 2))
```

These intervals describe sampling uncertainty. They cannot account for different testing conditions or selection of a best trial.
