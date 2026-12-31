# RiverRat against Slumbot · third registration

This plan fixes one new match before the first hand. It measures how much RiverRat earns against [Slumbot](https://www.slumbot.com/), the public poker bot it studied during development. The result applies to this opponent and format. It cannot establish a general poker ranking.

Two earlier attempts ([first](slumbot-plan.md), [second](slumbot-plan-2.md)) stopped after 15,210 and 15,796 of 57,600 hands. Each ran on one computer and could not continue after an interruption. We never calculated a score for either, and none of their hands count here. The player, the number of hands and the scoring method stay the same. The changes are in how we handle interruptions and lost replies.

### Game

RiverRat will play 57,600 hands of heads-up no-limit Texas hold’em on Slumbot’s anonymous, play-money service. Each hand starts with 20,000 chips per player, blinds of 50 and 100 and no rake. We will play 576 blocks of 100 hands. Each block opens a new session in the big blind, then alternates seats. RiverRat will use the same frozen strategy throughout. The service deals the cards. The player sees only its own cards, public cards and the betting history. We will send at most eight requests per second over at most ten connections.

### Interruptions

One program talks to Slumbot and writes every request and reply to disk. The poker decisions run on separate computers. A decision depends only on a random seed fixed for that hand and on the hand’s public history, so another computer of the same type can rebuild an unfinished hand and continue it. In a test before this match, two computers made identical decisions on 144 of 144 practice hands.

We may pause the match, restart it, or change how many hands we play at once. We will continue from the saved point and never replay or replace a hand that was dealt.

### Lost replies

If a request gets no usable reply, we will not send it again. That hand stays **unresolved**. We will count it against us and for us: the lower end of our interval assumes RiverRat lost all 20,000 chips, and the upper end assumes it won them. If the lost hand was in the big blind, the next slot is left out because a new session has to start in the big blind. No cards were dealt for that slot, so it does not affect the score.

### Score

The primary measure is **big blinds won per 100 hands** after accounting for the cards still to come on called all-ins. For an all-in called before the river, we will hold both players’ cards and the board so far fixed, count every legal way to finish the board and average the net payout. Every other hand keeps its actual result. We will also report the raw return. With a 100-chip big blind, mean chips won per hand equals bb/100.

The average covers all resolved hands. The 95% interval adds 1.96 standard errors on both sides of the range left by unresolved hands. The standard error is the sample standard deviation divided by the square root of the number of hands. The one-sided 95% lower limit uses 1.645. RiverRat beats Slumbot in this match if that lower limit is above zero. As checks, we will repeat the calculation with standard errors based on whole blocks, and show both seats and both halves of the match. We will say so if a check changes the conclusion. At an assumed standard deviation of 2,041 chips, the margin is about ±16.7 bb/100.

### When play ends

Play ends after all 576 blocks, or 24 hours after the first request, whichever comes first. In both cases **we will publish the score of all hands played**, with their number. No one looks at results before play has ended and the checks below have passed. The program reports only counts, speed and temperatures, so neither the end of the match nor any pause can depend on the score.

Play halts if a hand breaks the rules of the game, a payout does not match the cards, the service keeps refusing requests, or more than 60 hands are unresolved. We will describe any halt. We will continue only if we can fix the cause without changing the strategy, the sample or the scoring.

### Checks

Before scoring, a separate program rebuilds every hand from Slumbot’s own replies, confirms the cards and bets are legal, and settles every payout with two independent implementations. Two programs count the all-in outcomes. Fresh copies of the player repeat a predetermined sample of one hand from every second block, 288 in a full match, and every decision has to match. If a check fails, we will publish that instead of a score.

### Comparison

We will show the published Slumbot results for [GTO Wizard Dynamic and Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/), [Supremus](https://arxiv.org/abs/2007.10442) and [ReBeL](https://arxiv.org/abs/2007.13544), one average per engine in descending order, with their uncertainty and scoring methods. GTO Wizard’s row uses its best reported trial, Dynamic. For Dynamic, the closest match in scoring, we will also estimate the gap, combining the standard errors of the two studies in quadrature and taking Dynamic’s as 8.2 divided by 1.96.

These engines played Slumbot separately. Test dates, scoring methods, opponent versions, preparation and time limits can differ. A higher average cannot establish that RiverRat beats another engine in direct play. The benchmark measures the research engine. The browser version runs a shorter search and has no measured win rate.

### Commitments

These SHA-256 digests bind the player, the programs and the random seeds before play. Hands and session credentials stay private.

| Input | SHA-256 |
|---|---|
| Player package | `9487c607db956d982a8ca99e7f44c70270f0ad5a7f3a7ed8dcf37a66ad4c3f42` |
| Match configuration | `1bbe1c017284e915df5df22547cdf7b55d4b7412c1be890184cd5551e11efd37` |
| Match and scoring programs | `776ecbd8d069ea08938e5e5693b48e48a0646e01b48e52154d60e6dcdb62ce30` |
| Random seed | `9142cf50512cebc1aa4396e09a8f74cf7d04fa5c23f64ea2e77b0a980c08a920` |
