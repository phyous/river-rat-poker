# River Rat

[Play a hand](https://phyous.github.io/river-rat-poker/play.html?model=population) · [Read the model card](https://phyous.github.io/river-rat-poker/) · [Choose a table](https://phyous.github.io/river-rat-poker/play.html)

River Rat plays no-limit Texas hold’em in your browser. Try the latest model, **Population**, one-on-one. After a hand, open **What it was thinking** to see which moves it considered and how often it would play each one. For tables with up to six players, choose **Balanced**.

## How it plays

Three small neural networks learn from self-play how future betting changes the value of each hand. A Rust solver uses those estimates to compare bets and possible replies as you play.

What does your raise reveal about your cards? Balanced assumes you play like it does. Population learned from 5,376 simulated hands against three other bots. When you raise to 250 chips and it calls, its estimate that your cards share a suit goes from Balanced’s 27% to 31%, before accounting for visible cards. The model starts fresh each hand.

## Results

**bb/100** means big blinds won per 100 hands. The big blind is a forced bet that sets the stakes. At 100 chips per big blind, +5 bb/100 means winning 500 chips per 100 hands on average. A negative number means a loss.

| Test | Result in bb/100 | 95% interval |
|---|---:|---:|
| Population against Parciver’s fixed strategy | +56.96 | +16.04 to +97.88 |
| Balanced G4 against the same opponent | +32.48 | −2.97 to +67.93 |
| Population’s gain over Balanced on matched deals | +24.48 | −17.90 to +66.87 |

Each version played 4,096 hands, with the same deals from both seats. **Population predicted hidden cards more accurately. Its advantage in chips remains uncertain** because the interval for the gain includes zero. The browser uses the same Population weights with less time spent searching than the research engine.

In a separate test, our **Specialist** studied Slumbot before playing 100,000 fresh hands. Its luck-adjusted score was +21.00 bb/100. GTO Wizard Dynamic reported +19.4 and Supremus +17.6 against Slumbot. The uncertainty in these separate matches leaves their relative strength unresolved. [See the comparisons and sources](evals/README.md).

## What we learned

- **Where accuracy improves matters.** Against River, nearly 80% of the initial prediction gain came in small pots where neither player raised before the flop.
- **One training run can test many settings.** Tracking 24 ways to average the same network updates cut a small experiment from 77 seconds to 5.5 seconds. All 24 models matched the separate runs exactly.

## Explore the code

[Refit Population with the included data](population/README.md) · [Build the Rust player](engine/population/README.md) · [Explore self-play training](train/README.md) · [Run the site locally](site/README.md)
