# Closing report: the search for new machine learning

Nothing new to machine learning was found. This project set out to find something new. It built small simulated
worlds, wrote down ideas, tested each against simple rivals, and had each result attacked by a second party. This
page says what came out, how far to trust it, and what can still be used.

## 1. The result

Of 11 frozen experiments, 9 were killed, 1 stayed undecided and 1 survived. The one that survived, Testament, is a
known statistical method (online empirical Bayes) in new clothes. An ordinary library does as well once it is read in a
better way.

"Frozen" means: the claims and the gains they need were written into git before the one full run that counts.
A claim is *supported* if its whole 95% interval reaches the needed gain, *refuted* if none of it does, and
*undecided* otherwise. One refuted claim kills the idea. A computer program decides this, not the author.

We also searched the literature for the four best candidates for something new. All four turned out to be partly known
([novelty.md](research/novelty.md)). The last three leads were dead as well ([leads.md](research/leads.md)).

## 2. The eleven experiments

How to read the table:

- All experiments ran in small simulated villages. Each link leads to the full page with its review.
- "Idea minus rival" comes from the full run. A negative number means that the idea did worse than the simple rival.
  Each number has the unit of its own experiment, so rows cannot be compared. "Needed" is the gain fixed beforehand.
- Each experiment had several claims. The table shows the one against the main simple rival. We chose that rival
  by hand. For the price of copying, which has no rival, it shows the main claim.
- "Same status" compares the verdict on each claim in the full run with the reviewer's run on fresh seeds.
- † marks numbers and counts that stand only in the text of the page and were kept by hand. All others are computed again from stored data.

<!-- table:start -->
| Experiment | Idea in plain words | Simple rival | Idea minus rival [95% interval] | Verdict | Claims with the same status on fresh seeds | What the reviewer changed |
|---|---|---|---|---|---|---|
| [Mortmain](lab/mortmain.md) | Deaths teach a village which habits kill. Houses bet wealth on each warning. | Count deaths, blame the worst suspect, avoid it | 0.028 [0.022, 0.033], needed 0.051 (log welfare) | killed | 7 of 9 † | A second plain method draws level (lead 0.001 [-0.005, 0.006]). Where the deadly habits kill only half of those who have them, it no longer has fewer deaths than neural nets. † |
| [Case Law](lab/case_law.md) | Words live on as a few example cases. The village keeps the cases it disputes. | A written archive | -0.169 [-0.255, -0.084], needed 0.050 (share of harvest) | killed | 8 of 9 † | One broken control repaired. Wrong rulings explain only a part: with true rulings, disputed cases beat random ones by 0.003 [-0.052, 0.057]. |
| [Farkas Minds](lab/farkas.md) | Treat what people say as constraints, and prove that somebody lies. | Robust regression | -0.011 [-0.017, -0.004], needed 0.020 (regret, 0 to 1) | killed | 9 of 9 † | A better plain method leaves the idea 0.037 [0.016, 0.058] behind. The loss comes from acting on a lie before the trial ends. † |
| [Shared-Fate Mind](lab/shared_fate.md) | Store knowledge as a code over memory cells that seldom die together. | Keep copies | 0.022 [-0.002, 0.045], needed 0.050 (share of energy) | killed | 5 of 7 | The small lead is real: 0.032 [0.015, 0.049] over all 36 seeds. Too short tuning was not the reason for the failure. |
| [The Known Lie](lab/known_lie.md) | A shared drum of known noise shows a village its own echo. | Make no noise | -0.121 [-0.124, -0.117], needed 0.000 (nats per tick) | killed | 10 of 11 † | Silence wins because noise costs energy, not because it teaches. Charge the silent village the same cost, and the drum leads by 0.035 [0.031, 0.038]. |
| [Thick Present](lab/thick_present.md) | Plans meet in an imagined future and so avoid each other. | Two scripted teams that share all they know | -0.041 [-0.057, -0.026], needed 0.000 (share of openings) | killed | 11 of 11 † | Contact was not needed: dividing the sites once and for all is only 0.016 [0.004, 0.027] worse. † |
| [Zestrea](lab/zestrea.md) | The dead leave behind how to learn, not what they knew. | A library of what elders believed | -0.070 [-0.076, -0.063], needed 0.020 (food) | killed | 13 of 13 † | The stated reason was wrong. Another small object without single facts beats the library by 0.015 [0.014, 0.016]. † |
| [Mythos](lab/mythos.md) | Hide rare facts in stories that a faulty memory repairs by itself. | Random strings as code words | 0.051 [0.036, 0.065], needed 0.150 (share of facts kept) | killed | 8 of 8 † | A book of ordinary stories, made without dreams, is better. The idea against it: -0.019 [-0.023, -0.016]. † |
| [Testament](lab/testament.md) | Each dying elder adds to one small object of 104 numbers. | A library from which each newborn picks one elder | 0.0113 [0.0105, 0.0121], needed 0.008 (food) | survived | 8 of 8 | The way of reading wins, not the object. A library whose readers blend several elders does as well (ahead by 0.0021 [0.0006, 0.0036]). |
| [Principles](lab/principles.md) | A learner that is not told the form of the rules finds them in a village's meals. | A book of the best average recipes | 0.061 [0.030, 0.093], needed 0.050 (score, 0 to 1) | undecided | 3 of 3 | A better kept book closes the gap (lead 0.013 [-0.011, 0.037]). Nothing shows that principles were learned. |
| [Price of Copying](lab/price_of_copying.md) | Copying feeds people today and costs their heirs knowledge. | No rival mind. The plain answer is: it costs nothing | -0.015 [-0.027, -0.002], needed 0.050 (knowledge lost by copying) | killed | 3 of 5 | Four readings corrected. People who only repeat the richest do cost knowledge: 0.051 [0.030, 0.072]. |
<!-- table:end -->

## 3. What happened again and again

**A simple rival was hard to beat.** Ten experiments had a simple rival: a count, an archive, a plain regression, a
fixed script. The simple rival was clearly ahead in 5 of 10. In 4 more the idea did not show the lead that had been
asked for. Only 1 of 10 showed it. So "the simple rival usually won" is a little too strong. What holds is that
the idea almost never won by enough to be worth its trouble. In the review a plainer method then came level or ahead
in four of these last five: Mortmain, Mythos, Testament and Principles. One of the five wins needs a remark: in The Known
Lie, silence wins because noise costs energy. It teaches the village almost nothing.

**The numbers mostly repeated.** Of the 93 frozen claims, 67 were supported, 8 stayed undecided and 18 were refuted.
On fresh seeds 85 of 93 claims got the same status. Of the 8 that changed, 5 became undecided and 3 became decided.
Turned from supported to refuted or back: 0.

*How we counted.* We take every claim in the eleven `claims.json` files. We compare its status in the full run with its
status when the reviewer ran the author's own frozen code on fresh seeds alone, judged by the same rule. Seeds are not
pooled, and the reviewer's new rivals do not count. An earlier count by the project also gave 85 of 93. We
counted again from the pages and files and got the same. One choice matters. In Case Law the reviewer repaired a broken control.
With the repaired control the count is 86.

Do not read too much into this number:

- The reviewer ran the same code, so a mistake in the code repeats as well.
- Many claims were easy, such as beating a version with a part removed.
- A status can stay while the number shrinks. In Principles the lead over the book fell from 0.061 to 0.029 and the
  status stayed the same.
- Most fresh runs had fewer seeds. That alone turns some claims into "undecided".

**The stated reasons often did not hold.** The reviewers upheld all 11 verdicts. The reasons did worse. In 8 of 11
experiments the review says that a stated reason or reading was wrong. In the other 3 it narrowed one.
*How we counted:* one experiment counts once, however many corrections it has, and the review must say so in plain
words. `table.py --hand` prints the sentence for each. This is our reading of text, so it is softer than the count of claims.

An example: Zestrea lost to a library of facts. The author concluded that facts are needed. The reviewer built another
small object that holds no single facts, and it beat the library. The number was right and the reason was wrong.

**Claims and reading had gaps.** In 3 experiments a claim was set so that it was too easy, could not fail, or could not
be passed. In at least 4 the reviewer found a close paper that the authors had missed.

## 4. The working method, as a checklist

Steps marked (!) are lessons. We did not follow them, or not always.

Before building:

- [ ] Say who outside the project would care about a yes, and who about a no. (!)
- [ ] Read the closest papers in full, not their summaries. (!)
- [ ] Run the simplest rival first. Measure the best possible result too. If the room between them is small, stop. (!)
- [ ] Use at least one public task that you did not make. (!)

Before the run that counts:

- [ ] Fix how large a gain must be before tuning starts, as a share of the room that is left. (!)
- [ ] Put every other method in the idea's place, also one that does nothing. If all of them pass, the claim tests
      nothing. If a perfect method fails, it cannot be passed. (!)
- [ ] Give the rival the same number of tuning trials as the idea. Keep a record of all trials. (!)
- [ ] Keep tuning seeds and test seeds apart. Work out from the tuning runs how many test seeds are needed. (!)
- [ ] Write down which results you already expect.
- [ ] Freeze the claims in a commit of their own. Also give a copy or its hash to somebody outside. (!)

The run:

- [ ] Run once, every method on the same seeds. Let code decide the verdict.
- [ ] Report a failure as it is. Do not move the line.
- [ ] Mark everything that you looked at afterwards as exploratory.
- [ ] Write each reason as a guess until an experiment has tested it. (!)

The review, by somebody who did not build it:

- [ ] Check in git that the claims came first and did not change.
- [ ] Repeat the run on fresh seeds.
- [ ] Look for leaks and broken controls.
- [ ] Build a stronger simple rival, with the same tuning budget.
- [ ] Change the world in a way that the author did not think of.
- [ ] Test the stated reason itself: change only that one thing. (!)
- [ ] Leave the frozen files alone. Put corrections next to the original text.
- [ ] End with the strongest sentence that is still honest.

## 5. Limits

- **Authors and reviewers were AI agents.** They may share the same blind spots. "Independent" here means that the reviewer
  did not build the experiment. We have no record of a check by a human expert.
- **Only the project's own git history shows the freeze.** In all eleven cases the claims entered git before the result, and
  neither file was changed afterwards. But the times come from the project's own machine, and we have no outside proof of them.
  Git cannot show whether a full run was made before and thrown away.
- **The freeze did not make the predictions blind.** In 9 of 11 experiments the page says that the authors already
  expected the outcome, or a part of it, from tuning. The freeze stopped them from moving the line. It did no more.
- **The project built the worlds.** Their hidden rules were chosen by the same side that tested the ideas. Nothing was
  tried on a public task. Nothing here shows that a result holds elsewhere.
- **Nothing shows that this way of working is better than another.** We did not compare it with anything. We saw that it
  caught wrong reasons. We do not know how many it missed, or what a simpler check would have caught.
- **The closest papers were not read in full.** Many were seen only as a summary, and some sites were blocked. "Not found" means
  not found in a short search.
- **The method is not new either.** Similar ones are already published. Most of the first of these papers was read for this
  project, and only a summary of the other two:
  - [arXiv 2612.15554](https://arxiv.org/abs/2612.15554) tests a workflow for AI research agents with claims fixed beforehand,
    checks and attacks. It made reports easier to trace. It did not measurably lower the number of false findings there.
  - [arXiv 2604.22080](https://arxiv.org/abs/2604.22080) argues that research by AI agents needs experiments that try to break the claim.
  - [arXiv 2606.23175](https://arxiv.org/abs/2606.23175) reports AI agents that reach a right answer with a wrong mechanism. That is close to what
    we saw with our own stated reasons.

## 6. What still has use

- **The core world, [`kronos_world`](world/README.md).** A valley where people must find out how to cook a root, with hidden
  rules. It is repeatable, limits what a mind can see, and has a list of simple rivals. The best legal one is a plain
  watcher that seldom tries new things: it scores 0.680 against 0.619 for the usual watcher. Use it to practise or to
  test a tool. Do not use it to claim something new. No learner was shown to hold principles in it.
- **The lab contract, `kronos_lab/core.py`.** One small file. It freezes claims, refuses a full run if they
  changed, runs every method on the same seeds and computes the verdict. It can serve other simulations. It does not
  stop anybody from running twice or from writing a bad claim.
- **The crowded valley, [growth.md](world/growth.md).** A second setting where food matters, because room is ample and pits
  get crowded. A village of people who learn alone grows to 107 people, one where people may watch a neighbour to 190. It is for
  questions about survival and children. Leave out the poor valleys, 16 of 48 valleys in the tests. It is research code in
  `docs/world/growth/` and not part of the `kronos_world` package.

What would reopen the search is written in [leads.md](research/leads.md). In short: a new question must be testable on a
public task, and a win must hold there too.

## 7. How to run it again

Install as the [README](../README.md) says. Then, from the main folder:

```bash
python docs/report/table.py             # the table and every count of this page
python docs/report/table.py --hand      # what was kept by hand, and the page it comes from
python docs/report/table.py --history   # when claims and results entered git
python -m pytest tests/test_report.py   # do this page and the script still agree?
python -m pytest tests/lab              # tests of the experiments
python -m kronos_lab list               # names of the experiments
python -m kronos_lab full farkas        # one full run; it overwrites result.json
git diff --stat                         # after it: is the result the same? cpu_seconds will differ
```

Two experiments were run in pieces. Price of Copying and Principles need the steps on their own pages, about 6 and 2
CPU hours. The other 9 took about 2.7 CPU hours together. The fresh seeds, rivals and changed worlds of the reviewers
are in the `review.py` of each experiment. Some checks were one-off scripts that were not kept. The pages say which.
