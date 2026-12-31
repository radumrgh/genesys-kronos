# Review of the three candidate worlds

Written by an independent reviewer who tried to beat each world on fresh seeds, before the design in [DESIGN.md](DESIGN.md) existed. Kept word for word. The code is in `earlier_worlds.tar.gz`.

## Lean Season (ecology world)

**Verdict.** usable-if-changed

**Gates on fresh seeds.** 12 paired seeds 5000-5011, 2,400 ticks, random = 0, oracle = 1, 95% t intervals.

- G1 PASS: rule 0.169 [0.126, 0.212].
- G2 PASS on the mean, not firm: solo 0.336; gain 0.167 [0.143, 0.192]. Pooled with the designer's seeds (24 in all) 0.177 [0.155, 0.199], which clears 0.15.
- G3 PASS: talk 0.552 [0.503, 0.600]; gain over solo 0.215 [0.185, 0.245].
- G4 PASS for learners limited to the world's speech: best is 0.570 [0.514, 0.625]. FAIL, on the line, against a free perfect shared table: my version reaches 0.810 [0.787, 0.833].
- G5 PASS on the designer's unbiased test: hermits aged 400-600 earn 0.120 +- 0.037 less energy per tick than the village.
- G6 PASS but small: marks +0.077 [0.049, 0.105] over solo; marks added to talk hurt, -0.050 [-0.068, -0.033].
- G7 PASS: designer's figure 3.6 CPU s per 1,000 ticks for the heaviest learner. My heavier rival takes about 11 s.
- G8 PASS: idling scores -0.169, below random.

**Best exploit.** None found above 0.6. Seven settings of the memoryless rule gave 0.17-0.22 on tuning seeds; the best of them scored 0.170 [0.125, 0.215] on fresh seeds. Death wipes illness still to come, so careless eaters escape part of the cost, but by my arithmetic (not simulated) each short life still loses more than it saves. The oracle is close to the best its planner can do: nine other settings scored 0.96 to 1.03 of it. Two leaks: learners are handed the true average harm and the exact delay curve as starting beliefs, and with fewer poisonous plants the shared table beats the oracle (1.015), so the oracle is not a true ceiling.

**Best simple learner.** Within the rules: each person says only what it found out by eating, listeners keep each speaker's latest word and add up the evidence. 0.570, only 0.018 [0.001, 0.035] above the designer's talker. Two different designs stopping near 0.57 suggests a real limit of short-range speech.
Outside the rules: one free table that works out jointly which meal made people ill. 0.810, which is 0.049 [0.030, 0.068] above the designer's best.
Room left for a mind that must speak: about 0.24 up to that table.

**Fragility.** The most fragile of the three. 14 changes of 30%, 8 seeds each. Failures on the mean:

- Poisonous share +30%: G2 fails (solo is 0.072 WORSE than the rule) and G3 fails (0.116).
- Poisonous share -30%: G4 fails even for ordinary talk (0.842).
- Harm +30%: G2 fails (0.073).
- Free table passes 0.8 with harm -30% (0.818), poisonous share -30% (1.015) and regrowth +30% (0.874).
- G2 only just holds with regrowth -30% (0.152) and energy use +30% (0.155).
Drift, illness delay and life length are safe. G5 was not rerun under changes.

## CRAFT (version 3, frozen)

**Verdict.** usable

**Gates on fresh seeds.** 12 paired seeds 5000-5011, 10,000 ticks, 95% t intervals.

- G1 PASS: rule 0.068 [0.024, 0.112].
- G2 PASS: alone 0.309 [0.215, 0.403]; gain 0.241 [0.152, 0.330]. Pooled over 28 seeds 0.248 [0.194, 0.302].
- G3 PASS: watch 0.565 [0.475, 0.655]; gain 0.256 [0.155, 0.356]. Pooled 0.291 [0.230, 0.352].
- G4 PASS, with more room than the designer reported: free shared net 0.672 [0.590, 0.755], pooled 0.717 [0.671, 0.763]; free shared table 0.611 [0.536, 0.685].
- G5 PASS but weak: village minus the best age band of an isolated person 0.139 [0.031, 0.248].
- G6 PASS: tablets +0.199 [0.130, 0.268] over alone. They add nothing to watching: -0.040 [-0.099, 0.020].
- G7 PASS: 5.8 CPU s per 1,000 ticks for the shared net; about 10 for my heavier net.
- G8 PASS by construction.

**Best exploit.** A person who remembers ONE recipe and one number: watch now and then, adopt what looked better, vary it sometimes. No table, no statistics. It scores 0.444 [0.346, 0.542] on fresh seeds. That is 0.135 [0.051, 0.219] above the full isolated learner and 0.121 [0.054, 0.188] below the watching learner. Eight other settings gave 0.45-0.48 on tuning seeds, so it does not reach 0.6. About half of the social gain is therefore plain imitation; any architecture must beat this imitator, not only the isolated learner. I found no leak of hidden state and nothing that beats the oracle.

**Best simple learner.** Within the rules: the designer's watcher, 0.565. I did not build a better one.
Outside the rules: a larger, longer-trained ensemble of nets on a free shared memory, 0.689 [0.600, 0.777], and a learner given the true form of the process with a more careful fit, 0.619 (one valley collapsed to 0.15). Both on 4 tuning seeds only, not on fresh seeds. Neither came near 0.8.
This is the only world where free, perfect sharing still leaves the problem unsolved. The cost: nobody has shown the remaining gap can be closed.

**Fragility.** The most robust on the mean. 12 changes of 30% (treatment differences, pit size, exactness, onlooker error, fetching time, and noise-free variants of none), 6 seeds each except that raw distance was not tested: in fact five constants, ten settings. G1, G2, G3 and G6 held on the mean in all ten. Lowest values: G2 0.160 when food must be more exact; G3 0.234 when fetching is quicker. G4 held for watching (highest 0.734 when exactness is relaxed); the shared table and net were not rerun under changes. G5 stayed positive on the mean (0.106 to 0.384), but with 6 seeds its interval includes zero in nine of ten settings. The real weakness is variation between valleys: watchers range from 0.30 to 0.79 on the 12 fresh seeds, so studies need about 24-30 paired seeds.

## SOCIETY (the village of hidden constitutions)

**Verdict.** usable-if-changed

**Gates on fresh seeds.** 12 paired seeds 5000-5011, 1,000 days, 95% t intervals.

- G1 PASS: rule 0.134 [0.132, 0.137].
- G2 PASS: alone 0.350 [0.343, 0.358]; gain 0.216 [0.208, 0.223].
- G3 PASS: designer's talk 0.529 [0.517, 0.541], gain 0.179 [0.166, 0.192]; with my talker that uses the same channel the gain is 0.290 [0.279, 0.301].
- G4 PASS for learners limited to the world's speech (best 0.640), FAIL by the designer's own yardstick of free shared memory: 0.853 [0.850, 0.855] with nobody in command.
- G5 NOT RERUN on fresh seeds; designer reports a pass.
- G6 PASS but very weak: wall +0.039 [0.029, 0.049] over alone; added to talk -0.006 [-0.020, 0.009].
- G7: designer's timings only (under 3 CPU s); not re-timed by me.
- G8 PASS by construction.

**Best exploit.** Coordination without a commander. The designer set aside the 0.924 planner because one mind commands everybody. No commander is needed: if everyone holds the same shared table, each can work out the same queue from what all can see. Using only the visible family of other people's complaints this scores 0.853 [0.850, 0.855]. The code also returns every person's exact complaint in obs(), although the description says only the family is visible; using that gives 0.925 [0.922, 0.928], level with the planner (0.933). So much of the gap above 0.75 is queueing, not knowledge. Without learning I found nothing near 0.6. The oracle is sound: better matching and forced specialisation add only 0.01-0.02.

**Best simple learner.** Within the rules: 0.640 [0.634, 0.646], which is 0.111 [0.101, 0.121] above the designer's best talker. Each message packs a person's last four cases into the allowed 6 bytes; listeners sort people into kinds with an online mixture and ask those who seem alike or were not asked lately. This is the rival the designer said was missing. Simplification: listeners use a running count of each speaker's cases that the message does not carry; it could be recovered by comparing messages.
Outside the rules: 0.853 as above.

**Fragility.** Very small intervals. 13 changes tested, 4-6 seeds each (30% where possible; whole-number constants move in larger steps).

- G1 and G2 held everywhere; lowest G2 0.180 with 8 remedies.
- G3 with the designer's talker fails with 4 remedies per family (0.126) and with 3 conversations a day (0.142). With my talker both pass (0.241 and 0.243).
- G4 for a free shared table with decentralised planning fails at every setting where I ran it (0.837 to 0.917).
- With 3 or 4 customers per maker even the designer's own shared rival fails (0.831, 0.864).
- My talker's result with 8 remedies (0.362) is invalid: its message code assumes at most 6.
Not tested: upkeep, longer life, and G5 under changes.

## Which to use

CRAFT (version 3), used as it stands as the main ground. Lean Season, with its constants moved to a safer point, as a second and independent world in which any positive result must be repeated.

1. It is the only world where a free, perfect shared memory still does not solve the problem: 0.717 [0.671, 0.763] over 28 seeds. The same kind of rival reaches 0.810 in Lean Season and 0.853 in Society. In those two, most of what is hard is getting facts across a narrow channel; in CRAFT it is also hard to know what to try and what to conclude.
2. Its gates depend least on fine tuning. The first three and the records gate held on the mean at all ten changed settings. Lean Season loses two gates when the poisonous share rises by 30%.
3. It separates kinds of knowledge with different lifetimes: recipes expire when a pit closes, the way treatments work does not. That gives a clear question: does a society come to hold principles, or only recipes?
4. A failed pot costs one person and a success teaches everyone who watches, so who pays for finding out is a real question in it.

What this choice does not give. The gap above 0.75 may not be closable: even learners told the true form of the process did not pass 0.8. Results vary widely between valleys, so 24-30 paired seeds are needed. A one-recipe imitator already gets 0.44. Records are redundant wherever people can watch. As a society it is thin. Society has the best question (whose experience applies to me?) and by far the tightest measurements, but its headline gap is partly a queueing puzzle.

Limits of my own test: the stronger CRAFT rivals ran on 4 tuning seeds only, the 30% checks used 4-8 seeds, and shared-memory rivals were not rerun on changed CRAFT worlds.

## What to combine

Start with CRAFT unchanged and add one part at a time, rerunning every gate after each. None of these combinations has been built or tested.
1. From Lean Season: distance. People and pits have places, and watching works only nearby. Skilled people are then sometimes absent for a physical reason, which is the honest way to find out whether tablets become worth their cost. Do not weaken watching just to make tablets win.
2. From Society: hidden constitutions. What is good food for one person is less good for another, and nobody can see why. A copied recipe then needs the question 'does this person's experience apply to me?', and the one-recipe imitator should lose ground. Use two kinds at first.
3. From Lean Season, only if 1 and 2 keep the gates: a short delay between eating and its effect, so that credit for a result is uncertain.
Leave out: Society's limited maker capacity (it adds a queueing puzzle), Lean Season's antidotes (no learner limited to real speech has yet used them), and the evading complaints (pits closing already make knowledge expire).

## What to fix

- CRAFT: add the one-recipe imitator (0.444) as a permanent rival. A new architecture must beat it and the watcher, not only the isolated learner.
- CRAFT: fix the seed count at 24-30 paired seeds before any claim. With 12 seeds the G5 interval is 0.031 to 0.248, and with 6 seeds it usually includes zero.
- CRAFT: show that the gap above 0.75 can be closed at all, for example with a learner told the true form that also explores well. If nothing passes about 0.8, state the practical ceiling and measure against it, because the oracle pays nothing for exploration.
- CRAFT: run the larger shared net (0.689 on 4 tuning seeds) on fresh seeds and over 20,000 ticks. G4 is not safe until that is done.
- CRAFT: do not claim that writing matters in the present version. Tablets help only people who cannot watch.
- Before claiming that memory or language is necessary in any of these worlds, freeze a trained world and retrain agents against it. Nobody has done this yet.
- Lean Season: move the poisonous share and the harm away from the edge, then rerun all gates. At +30% poisonous share, learning alone is worse than the rule; at -30%, ordinary talk reaches 0.842.
- Lean Season: stop giving learners the true average harm and the exact delay curve; let them learn these or start from rough guesses.
- Lean Season: build a stronger oracle. A shared table beats the present one (1.015) when fewer plants are poisonous, so it is not a true ceiling.
- Society: obs() must return only the family of other people's complaints, as the description says. At present it exposes the exact complaint of everyone.
- Society: report G4 as failed against free shared memory (0.853 without a commander), and separate losses from ignorance from losses from queueing in the score. Raising maker capacity alone does not repair it: at 3 customers a day the shared rival reaches 0.831.
- Society: replace the 0.528 talker with the 0.640 one as the rival to beat, after giving its message code room for more than 6 remedies and an explicit way to spot repeated cases.
- All three: say in advance whether free, perfect sharing counts for G4. The verdict on two of the three worlds depends on it.
