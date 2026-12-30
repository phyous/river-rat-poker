# RiverRat against Slumbot · second registration

The [first attempt](slumbot-plan.md) stopped without a completion record. Its last checkpoints covered 15,210 of 57,600 scheduled hands. We withheld the score. This study uses the same frozen player, fresh randomness and new deals. No hands or results carry over.

This plan fixes one new match before play begins. It measures how much RiverRat earns against [Slumbot](https://www.slumbot.com/), the public poker bot it studied during development. The result applies to this opponent and format. It cannot establish a general poker ranking.

### Game

RiverRat will play 57,600 hands of heads-up no-limit Texas hold’em on Slumbot’s anonymous, play-money service. Each hand starts with 20,000 chips per player, blinds of 50 and 100 and no rake. We will play 48 sessions of 1,200 hands, starting in the big blind and alternating seats. RiverRat will use the same frozen strategy throughout. The service deals the cards. The player sees only its own cards, public cards and the betting history.

### Score

The primary measure is **big blinds won per 100 hands** after accounting for the cards still to come on called all-ins. For an all-in called before the river, we will hold both players’ cards and the board so far fixed, count every legal way to finish the board and average the net payout. Every other hand keeps its actual result. We will also report the raw return. With a 100-chip big blind, mean chips won per hand equals bb/100.

We will report approximate two-sided 95% intervals using the sample standard deviation divided by the square root of the number of hands and a multiplier of 1.96. We will also report the one-sided 95% lower limit using 1.645, check uncertainty across consecutive 600-hand blocks and sessions, and show both seats separately. As a sensitivity check, we will also compute intervals using the eight parallel workers’ mean returns and a Student t distribution with seven degrees of freedom. We will flag any reversal of the conclusion about beating Slumbot. Shared conditions can still affect all workers. The fixed size targets an approximate 95% margin of 16.67 bb/100 at an assumed standard deviation of 2,041. The benchmark measures the research engine. The browser version runs on different hardware and has no separate measured win rate.

### Comparison

We will show the published Slumbot results for [GTO Wizard Dynamic and Complex](https://blog.gtowizard.com/dynamic-sizing-benchmarks/) [Supremus](https://arxiv.org/abs/2007.10442) and [ReBeL](https://arxiv.org/abs/2007.13544). We will list one average per engine in descending order, show the uncertainty and distinguish scoring methods. GTO Wizard’s row uses its best reported trial, Dynamic, with Complex in the details. The Supremus and ReBeL papers do not specify their Slumbot all-in treatment clearly enough to classify their results as raw or adjusted. We will show RiverRat’s raw winnings separately. For Dynamic, the closest match in scoring convention, we will also estimate the gap. We will combine the standard errors of the separate studies in quadrature, taking Dynamic’s standard error as 8.2 divided by 1.96.

These engines played Slumbot separately. Test dates, scoring methods, opponent versions, preparation and time limits can differ. A higher point estimate cannot establish that RiverRat beats another engine in direct play.

### Checks and stopping

We will log every scheduled attempt, validate the cards, bets and payouts for every completed hand with two independent implementations, and count all-in outcomes two ways. A fresh process will replay a predetermined sample of RiverRat decisions covering one hand per block. We will track progress, service health and resource use without consulting the score.

We allow 20 hours for collection, including a 10-minute safety margin, and one hour for the audit, with a combined limit of 510,000 CPU seconds. The sample will never grow based on results. We will never replace or resend a hand with an uncertain outcome. A lost response leaves that slot unresolved and, if needed, leaves the next slot empty so the next pair starts in the correct seat. We will stop for service refusal, invalid play, failed checks, more than 10 lost responses or a time or resource limit. We will report any interruption or missing hands and withhold a score if the sample or audit is incomplete. If all scheduled slots can be reconciled despite a lost response, we will calculate a sensitivity range by pricing each missing outcome at the maximum loss and maximum win. This range cannot qualify as a match result.

### Commitments

The following SHA-256 digests bind the fixed player package, analysis plan and random seed commitment before play. Session credentials and individual hands stay private.

| Input | SHA-256 |
|---|---|
| Player package manifest | `e4f0902129b280884f3e82c7dec64a99886a8459dd35e2318a1d048986eb60ad` |
| Evaluation registration | `ab55a03cff63dcb50039b65e1ea0478bd37bd4c6021369eb047680a41160adab` |
| Action seed commitment | `885c26ffc3f14abb87540df2dee23ea2e0f4a6e8273b5dcf300ee83722e40bf1` |
