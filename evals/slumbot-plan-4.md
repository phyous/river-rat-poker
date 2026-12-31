# RiverRat against Slumbot · 94,500 more hands

This plan fixes a second match by the same player before its first hand. We will combine it with the [first complete match](slumbot-plan-3.md) into one result of up to 152,100 hands.

### Why we are extending

**We have already seen the first result.** RiverRat averaged +18.59 bb/100 over 57,600 hands, with a 95% interval from +4.48 to +32.71. We decided to play more because that interval is wide, about ±14. The strongest published results against Slumbot rest on about 150,000 hands and have margins between ±8 and ±9. The new total should bring ours to about ±8.7.

Because we chose to extend after seeing a score, readers should be able to check that we are not playing until we like the number. So we fix the following now:

- **The headline will be the combined result of both matches**, whether it is higher or lower than +18.59.
- We will also show each match separately. The new match is the cleaner test, because nothing about its hands was known when we wrote this plan.
- The number of new hands is fixed at 94,500. We will not add hands to this pair of matches later to change the headline.

### What stays the same

The player, its settings, the opponent, the game and the scoring are those of the [first complete match](slumbot-plan-3.md). The player digest below is identical. So are the rules on interruptions, lost replies and halts. Each hand starts with 20,000 chips per player, blinds of 50 and 100 and no rake. We will send at most eight requests per second over at most ten connections.

We will play 945 blocks of 100 hands with fresh random seeds. Each block opens a new session in the big blind, then alternates seats.

### Score

The primary measure is **big blinds won per 100 hands** after accounting for the cards still to come on called all-ins, exactly as in the first match. We will also report the raw return.

For the combined result we put all hands of both matches in one list. The average gives every hand the same weight. The standard error is the sample standard deviation of all those hands divided by the square root of their number, and the 95% interval adds 1.96 standard errors on both sides. The one-sided 95% lower limit uses 1.645. As a check, we will repeat this with standard errors based on whole blocks of 100 hands. We will say so if the check changes the conclusion.

A hand that never gets a usable reply is not sent again and stays unresolved. The lower end of the interval assumes RiverRat lost all 20,000 chips on each such hand, and the upper end assumes it won them. The first match had none.

### When play ends

Play ends after all 945 blocks, or 30 hours after the first request, whichever comes first. In both cases **we will publish the combined score of all hands played**, with their number. No one looks at results before play has ended and the checks have passed. The program reports only counts, speed and temperatures.

Play halts if a hand breaks the rules of the game, a payout does not match the cards, the service keeps refusing requests, or more than 60 hands are unresolved. We will describe any halt. We will continue only if we can fix the cause without changing the strategy, the sample or the scoring.

### Checks

The checks of the first match apply to the new one: every hand rebuilt from Slumbot’s own replies, two independent settlements of every payout, two counts of every called all-in, and fresh copies of the player repeating one hand from every second block, 473 in a full match. Before combining the matches, the program rebuilds the first one again and has to reproduce its published numbers exactly. If a check fails, we will publish that instead of a new score.

### Comparison

We will show the combined result next to the published results for [GTO Wizard](https://blog.gtowizard.com/dynamic-sizing-benchmarks/), [Supremus](https://arxiv.org/abs/2007.10442) and [ReBeL](https://arxiv.org/abs/2007.13544) in order of their averages, with their uncertainty and scoring methods, and estimate the gap to GTO Wizard Dynamic as before. These engines played Slumbot separately, under different conditions. A higher average cannot establish that one engine beats another in direct play. The benchmark measures the research engine. The browser version runs a shorter search and has no measured win rate.

### Commitments

These SHA-256 digests bind the player, the programs, the random seeds and the first match’s full report before play. Hands and session credentials stay private.

| Input | SHA-256 |
|---|---|
| Player package, unchanged | `9487c607db956d982a8ca99e7f44c70270f0ad5a7f3a7ed8dcf37a66ad4c3f42` |
| Match configuration | `765d9a80f7f6223e1600f6087a9f6934b9b277da1db61c2c099a1689466b80fc` |
| Match and scoring programs | `0bc606e400857bb66a4a7999cea35e5b142e3f4c6498703d768e1cfcdc91ed20` |
| Random seed | `b4f7d1ef6a91487ffc38a79e319a0b31d2ca87a3d5e9d604414fd90d2adb4f9a` |
| Report of the first complete match | `7085e533db6b9268f2b73bdea705fab138f19fa059b75d2f28bd912d4401d82e` |
