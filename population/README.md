# Reproduce the Population model

When a player raises to 250 chips and you call, how often do their cards share a suit? In the example below, the original G4 solver estimates **26.9%**. Population estimates **31.1%**. The difference changes which hands River Rat prepares to face on the flop.

## Run the experiment

From the repository root, use Python 3.10+ and NumPy. A virtual environment keeps the dependency local.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "numpy>=2"
python population/reproduce.py
python -m unittest discover -s population
```

[The script](reproduce.py) refits the model from 5,376 simulated hands, checks the published forecasts and compares all 72 coefficients with the [browser weights](../engine/population/weights.json). It writes temporary files only. Once NumPy is installed, everything runs offline.

## How the fit works

1. Start with G4's probabilities for 169 types of starting hand after the first round of betting. For example, all six ways of holding two kings belong to one type.
2. Train on two opponents at a time, giving each equal weight. [The model](model.py) learns how far to shift G4's probabilities using card ranks, suitedness, the betting sequence and G4's estimate. It limits extreme shifts and keeps 10% of the original distribution.
3. [Score](grade.py) the predictions on the opponent left out of each fit. Give higher scores to forecasts that put more probability on the cards actually dealt. Account for the two cards River Rat holds. A hand that ends before further betting is possible contributes zero change.
4. Average the three sets of coefficients, then freeze that one model for browser play. It uses the public betting history and G4's estimates. It does not update its weights from your play.

The compressed [rows](data/rows.jsonl.gz) contain simulated deals and actions through the first betting round. The [G4 estimates](data/policies.jsonl.gz) contain only position, betting sequence, hand types and probabilities. The opponent's cards serve as training and scoring labels. The forecast function never sees them.

## What you should see

The values below measure improvement over G4 in average log probability, in units called nats. Positive values mean more accurate card forecasts on average. Each interval accounts for testing three opponents and for playing the same deals from both seats.

| Opponent left out | Deals played twice | Gain per hand | Simultaneous 95% interval |
|---|---:|---:|---:|
| [River R-NaD v3](https://github.com/protortyp/river) | 2,048 | +0.05551 | +0.02878 to +0.08223 |
| [Lynx-5t](https://github.com/jakobfigur/lynx-poker) | 512 | +0.08553 | +0.05388 to +0.11718 |
| [ovb3 v2](https://github.com/twoutlook/ovb3_gtow_benchmark_public) | 128 | +0.04912 | +0.00375 to +0.09448 |

These [scores](data/report.json) belong to three separate [fits](data/models.json). They measure card prediction. Whether the averaged model wins more chips requires a separate match.

## Read the examples

River Rat sits in the big blind, which costs 100 chips. The opponent acts first. The script shows the opponent's possible cards before excluding any known cards. A hand can contain an ace and also be a pair or share a suit.

| Sequence | What happened |
|---|---|
| `ck` | The opponent calls, then River Rat checks. |
| `b250c` | The opponent raises to 250, then River Rat calls. |
| `b250b1000c` | The opponent raises to 250, River Rat raises to 1,000, then the opponent calls. |
