# What would be new here?

The aim of this project is to find something new in machine learning. On 2026-12-31 three agents searched the literature, a fourth named results we could reach, and a fifth tried to show they were already known.

**How far to trust this.** Nobody read a paper from start to end. Several sites were blocked (Nature, PubMed Central, eScholarship), and many works were seen only as search summaries; each is marked. "Not found" means not found in one evening. The works listed at the end must be read in full before anything is called new.

**Nothing found in this project so far is new to machine learning.** All four candidates below are partly known.

## The bet

I would accept a paper on candidate 1, but not in its present form. 'Copying makes data poorer for a learner' is too close to Jia and colleagues (2019) and to the work on data coverage. I would accept this sharper version:\n\n'In a society that makes its own data, we measure how many units of food today copying buys, and how many units of transferable understanding it costs. That cost is, or is not, fully predicted by simple measures of coverage.'\n\nTwo outcomes could carry a paper:\n1. A forecast from coverage, fixed beforehand, predicts what any village can know, across copying shares, expiry rates and worlds. A one-number law is worth more than a claim of mystery.\n2. Coverage clearly fails to predict it. Two sets with the same distinct pots, pits and spread of treatments teach different amounts, and the reason is shown. This would be more surprising. I put it below the proposer's 30%, because the present fitter favours the simple count by construction.\n\nThe second half, odd cooks paying for themselves, belongs in the paper only as the consequence that makes the cost matter. Alone it would read as a new instance of Rogers' paradox and of mavericks among followers.\n\nCandidate 2 should be folded into the same paper as a second axis, expiry. The test is whether the curve departs from the known trade-off between number of tasks and samples per task. Alone, I would reject it as expected.\n\nCandidate 3: a good internal check or a workshop note.\n\nCandidate 4: if both fates were truly stable, I would accept it more gladly than candidate 1. I would not plan around it.\n\nIS ONE TOY WORLD ENOUGH? No, not for a main-conference paper with a general claim. Craft was tuned heavily on a few seeds, its fitter is told the form, and critics of the maverick model showed how such results can come from implementation. One world is enough for a workshop paper, or for a paper that claims something only about Craft. For the general claim I would want at least two more settings: a plain linear one where the answer can be calculated, and one not built by the authors, such as a public benchmark or real experiment records.

**What became of the bet:** it was [run and killed](../lab/price_of_copying.md). Looking at neighbours costs the heirs
nothing at equal pots (0.002 [-0.014, 0.017], 200 fresh valleys). No common law of coverage was found either. The
review adds a close parent that was missing here: Bastani, Bayati and Khosravi, arXiv 1704.09011, who show that purely
greedy data suffice for learning when situations vary enough.

The three leads left after that are in [leads.md](leads.md). None holds anything new.

## The candidates

### Price of copying

PRICE OF COPYING. The copying that feeds a village today makes its shared experience poorer in principles. At an equal number of pots, the more of the village that copies, the less a fixed, strong learner can extract about how treatments work, measured by food at a pit nobody has seen. Second, bolder half: when recipes expire fast enough, a village with a small share of people who deliberately cook differently ends up with more food over its whole run than a village where everybody copies.

**Closest work.** Links marked 'summary' were seen only as search summaries. March 1991, exploration and exploitation in organizational learning: fifty simulated people, value of keeping beliefs diverse (summary, https://arken.nmbu.no/~sigury/AOS_234/320_Pensum/March_91_Exploration%20and%20exploitation.pdf). Banihashem, Collina, Slivkins, ICML 2026: self-interested bandit learners fail to explore together, one fixed problem (abstract through the fetch tool, https://arxiv.org/abs/2602.05835). Dimakopoulou and Van Roy 2018: diversity is needed when many agents share data (summary, https://arxiv.org/abs/1802.01282). Keskin and Zeevi 2018: a learner that always acts on its best guess can lock into a wrong belief (summary, https://scholars.duke.edu/publication/1363469). Xu and colleagues, ICLR 2024: sufficiently diverse tasks can make crude exploration enough, which argues AGAINST our claim (abstract through the fetch tool, https://arxiv.org/abs/2403.01636).

**What would decide it.** Vary the share of people who copy: 0, 25, 50, 75, 100%. Record the pots. Give exactly n = 500, 1,500, 5,000 and 15,000 of them, from the same number of pits, to one fixed fitter that is told the form, so the answer does not wait for experiment 1. Score by opening food at unseen pits, 48 fresh valleys, paired. Controls: random cooking; village cooking with treatments changed at random until it has as many distinct pots as random cooking; the same number of DISTINCT pots from each source. The simple rival is an explanation: 'only the count of distinct pots matters'. If that count predicts everything, the law is that count and we must say so. Second half: villages with 0, 5, 10 and 20% odd cooks, compared on total food, against three rivals: the watching village, a village where everybody varies a little more at the same cost, and the shared net. Refuted if knowledge at equal pots does not fall as copying rises, or falls by less than 0.05. A recorded watching run took about 7 CPU seconds, so the villages are cheap. Time one fit before fixing the grid.

**Chance, as guessed by the proposer.** First half about 60-65%: there is a hint in the data, but it shrinks as pots grow. That something beyond the count of distinct pots is needed: about 30%. Second half, that odd cooks pay for themselves in total food: about 25-30%, because gains of this kind have usually been eaten by their cost here.

**If it fails.** Useful. If copying costs no understanding, a village's ordinary diet is good enough, special explorers can be dropped from every later design, and it supports the view that changing pits supply enough variety by themselves. If only distinct pots count, we gain a one-number forecast of what any village can know.

### Expiry curve

EXPIRY CURVE. As pits close faster, there is a measurable point where inheriting principles overtakes inheriting recipes. The part that is not obvious: at an equal number of pots, faster closing also raises what the village truly knows about the mechanism, up to a peak, and beyond it knowledge falls because no pit is cooked long enough to be understood.

**Closest work.** Roberts-Gaal and Cushman 2023: volatility decides whether copying a causal model beats copying actions; the full text is blocked and must be read first (summary, https://escholarship.org/uc/item/78c4w10j). Yaman, Tian, Lindstrom, PNAS 2026: inherited general knowledge or inherited recipes in a fixed world, about equal by an earlier reading of a supplementary plot (https://arxiv.org/abs/2510.12837). Raventos and colleagues 2023: a network goes from memorising tasks to a general method once training tasks are diverse enough (abstract through the fetch tool, https://arxiv.org/abs/2306.15063). Aliakbarpour and colleagues, COLT 2024: many tasks with few samples each can suffice for shared structure (https://arxiv.org/abs/2312.13978). Keskin and Zeevi 2018: drift at a critical rate may free a learner from lock-in (summary, https://scholars.duke.edu/publication/1363469). Together these make the rise plausible, and the first four must be cited as its parents.

**What would decide it.** Vary the size of a pit over about six values, from one that closes several times in a life to one that never closes, with flood risk scaled to match. Compare at equal TOTAL pots, not equal time. Arms: inherited recipes; inherited principles found by the fitter; both. Rivals: watching, the shared neural net, and a recipe library read by blending and chosen by the look of the pit. The last is the most dangerous, because blended recipes can imitate a principle. Controls: a null valley where treatments act differently at every pit, so no principle exists; and pots taken evenly across pits, to separate 'more pits' from 'less copying'. Measure opening food at pits outside the village's habits. Freeze a predicted crossing before the run, from the fitter's learning curve on tuning valleys. Refuted if opening food at equal pots does not rise by 0.05 anywhere along the curve, or if the null valley shows the same rise. Run it first with the fitter told the form, then with the best learner of experiment 1.

**Chance, as guessed by the proposer.** A crossing against plain inherited recipes: about 65%, but modest news. A crossing against the best blended library: about 40%. The absolute rise at equal pots: about 40%. A clear peak: about 25%. If the learner must not be told the form, multiply by the chance that experiment 1 passes, which I put near one in two.

**If it fails.** Strong. If a blended library stays level at every rate of expiry, then 'principles' are not needed even where the world was built to need them, and that is worth reporting. It would also tell the owner to stop looking for understanding in this world.

### A floor under life length

A FLOOR UNDER LIFE LENGTH. At a fixed total number of pots, a village can trade more people for shorter lives only down to a floor. Below it, passing on beliefs stops gathering principles however many people are added, while passing on raw pots of the same size keeps working. Above it the two are equal, as in the Testament. The floor is higher when the learner is not told the form.

**Closest work.** Zhang, Duchi, Wainwright 2012/2013: when many machines each fit a part and are averaged, one error term depends only on the data per machine; the idea of a floor follows from this known statistics (summary, https://arxiv.org/abs/1209.4129). Beppu and Griffiths 2009, posterior passing (known through later papers). Prystawski, Arumugam, Goodman 2025: chains fail below a message capacity (https://arxiv.org/abs/2511.18220). Liu 2026: language-model agents omit from notes what they have not worked out, and giving two lives to each writer recovered part of the loss (through the fetch tool, https://arxiv.org/html/2611.18642). Aliakbarpour and colleagues 2024: a sharp minimum number of samples per task (https://arxiv.org/abs/2312.13978).

**What would decide it.** Mostly offline, on recorded pots. Fix 15,000 pots and split them into lives of 38, 75, 150, 300, 600 and 1,200. Arms with the same count of numbers passed on: beliefs added one death at a time; beliefs blended by averaging their PREDICTIONS (averaging the hidden numbers would be unfair, because the hidden state can be rotated without changing food); a random choice of raw pots; well-chosen raw pots. Reference: one learner with all pots. Do it twice: told the form, and not told. Then vary the number of lives at fixed length to test 'however many people'. Finish with a few live villages, because living learners also change what is cooked. The simple rival is a random handful of raw pots: if it matches beliefs everywhere, beliefs have no use here. Refuted if beliefs keep gaining from more people at the shortest lives as fast as raw pots do, or if beliefs and raw pots differ by less than 0.05 at every length.

**Chance, as guessed by the proposer.** About 45% for a clear floor with the form told, about 50% that being told the form changes who wins, about 30% for the full claim. Better odds than an architecture, because the statistics suggest it. The same fact makes it less surprising.

**If it fails.** Good. If beliefs work at every length, the small object is sturdier than theory suggests and can be used without a library. If raw pots win at every length, the Testament belongs to its linear world and should not be carried over to Craft.

### Two fates

TWO FATES. In the same valley, with the same people and the same number of pots, a village that starts with the principles keeps them for good, while one that starts without them never finds them. The gap does not close over many generations, because each village cooks what confirms what it already holds. There is a band of expiry rates in which both fates are stable.

**Closest work.** A 2019 model of interacting cultural traits, where the start decides the end and paradigm shifts show hysteresis (summary, https://arxiv.org/abs/1904.12972). Keskin and Zeevi 2018, lock-in as an attractor of the learner's own policy (summary, https://scholars.duke.edu/publication/1363469). Nguyen and Reddy, ICLR 2025: near the diversity threshold, training runs end either memorising or generalising, rarely in between (summary, https://arxiv.org/abs/2412.00104). In our own records: the Testament's doubt trap, where one village in four stayed stuck for 60 generations.

**What would decide it.** Give the first generation the true principles, no principles, or false principles of equal confidence. Run long enough for about ten to twenty generations with one fixed learner that passes on beliefs. Compare opening food late in the run, in the same valleys. Then move the rate of expiry slowly up and slowly down, and look for different paths. The simple rival is 'it is only slow': double the run length, and add a pooled learner that sees all pots. If the gap shrinks steadily with time, the claim is dead. Also needed: a village started without principles but fed 5% random cooking. If that alone moves it to the other fate, the mechanism is confirmed. Do not judge by a two-humped histogram alone, because valleys already differ greatly from each other. Run it only after a learner exists that can hold principles.

**Chance, as guessed by the proposer.** About 20-25%. Convergence is the more likely result, because new pits keep bringing fresh evidence. I list it because the reward is the largest and the villages are cheap once candidates 1 and 2 have run.

**If it fails.** Clear and quotable: starting knowledge washes out, so a society's understanding is set by its world and its habits and not by its history. The decay time of the gap would still be a useful number.

## What the sceptic found

**PRICE OF COPYING, first half: at equal pots, the more the village copies, the less a fixed learner can extract about how treatments work.** *partly known*

The core has been shown elsewhere. What is left is the dose curve and the explanation.

(1) Closest, and missing from the candidate's list: Jia and colleagues, Nature 2019. Chemists reuse popular reagents and conditions. Models trained on a SMALLER set of random reactions beat models trained on a larger human-chosen set (548 random experiments). This is 'copying makes shared data poorer for a learner', in real data. SUMMARY ONLY, site blocked: https://www.nature.com/articles/s41586-019-1540-5

(2) Schweighofer and colleagues, 'A Dataset Perspective on Offline RL': fixed learners compared on data from different behaviours. The measure is the number of unique state-action pairs at equal data size, which is almost exactly the rival 'only distinct pots count'. Expert data scores low on it, and some learners need it high. ABSTRACT AND PARTS OF TEXT READ: https://arxiv.org/abs/2111.04714

(3) Mediratta and colleagues, ICLR 2024: at a fixed 1M transitions, more varied data improves performance in new environments; more data without more variety does not. ABSTRACT AND PARTS READ: https://arxiv.org/abs/2312.05742

(4) Yarats and colleagues 2022: exploratory data serve tasks unseen when the data were collected. SUMMARY: https://arxiv.org/abs/2201.13425

(5) Evidence pointing the other way: Rendell and colleagues 2011, on how copying affects cultural knowledge. Summaries say heavy copying goes with MORE and longer-lasting knowledge in the population, with a collapse below a threshold. That is knowledge of options, not of mechanism, but it must be faced. SUMMARY, blocked: https://pmc.ncbi.nlm.nih.gov/articles/PMC3049108

(6) Kessler and colleagues 2026: watching an expert helps learners with an internal model most. ABSTRACT READ: https://arxiv.org/abs/2604.05777

NOT FOUND: a curve of knowledge of mechanism against the share of copiers, at equal data, where the society makes its own data.

A FAULT IN THE INSTRUMENT, seen in principles.py: the fitter averages repeated pots and gives each distinct pot the variance 0.12^2/count + 0.05^2. However often a pot is repeated, it can never count for more than about 7 single pots. So 'distinct pots matter' is partly built into the measuring device.

**PRICE OF COPYING, second half: with fast expiry, a village with a few deliberate odd cooks gets more food over its whole run than one where everybody copies.** *partly known*

As a principle this is old; only the setting is new.

Le, 'Who Pays for the Knowledge Models Copy?' (TMLR, 01/2027) joins model collapse to Rogers' paradox. It gives in closed form the share of people who must keep finding things out, in fixed and in changing worlds. ABSTRACT, INTRODUCTION AND PARTS READ: https://arxiv.org/abs/2611.06022. It concerns facts, not mechanism.

Weisberg and Muldoon 2009: 'mavericks' stimulate followers. SUMMARY: https://www.cambridge.org/core/journals/philosophy-of-science/article/epistemic-landscapes-and-the-division-of-cognitive-labor/95D16D3CB181A990FDFAC6E92CCF5709. Alexander, Himmelreich and Thompson reply that much of the benefit came from implementation errors, a warning for any toy model. SUMMARY: https://philarchive.org/archive/ALEELO

Sgroi 2002, on 'guinea pigs' who act before the herd: seen only as a mention inside a search summary, no direct link.

'Long-Term Value of Exploration': ordinary A/B tests often read neutral or negative while the benefit comes later through a shared stock, measured on a large live platform. ABSTRACT READ: https://arxiv.org/abs/2305.07764

Against the claim: Rendell and colleagues 2010, where strategies that almost only copy win even under rapid change. SUMMARY: https://pmc.ncbi.nlm.nih.gov/articles/PMC2989663

**EXPIRY CURVE: a crossing where inherited principles overtake inherited recipes; and at equal pots faster closing first raises, then lowers, true knowledge of the mechanism.** *partly known*

The crossing is known in kind. The peak is close to a theorem when pots are shared evenly over pits.

CROSSING. Roberts-Gaal and Cushman, CogSci 2023: volatility decides whether copying actions or copying a causal model wins. SUMMARY, blocked: https://escholarship.org/uc/item/78c4w10j. A sequel missing from the candidate's list, Roberts-Gaal, Bolic and Cushman, reports a large online experiment with people: groups pass on procedures when the world is stable and goals when it changes. SUMMARY, blocked: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12280920/

PEAK. Cioba and colleagues, AAAI 2022: at a fixed total budget there is one best number of samples per task, so performance rises and then falls. Proved for mixed linear regression; also seen in two image tasks, where the curves are noisy and flatten at large budgets. PARTS OF TEXT READ: https://arxiv.org/abs/2103.08463. Pots per pit at equal total pots is the same trade-off.

RATE OF CHANGE. Kouvaris and colleagues 2017 varied how fast environments switch. Too slow: only the first is learned. Too fast: only the average. In between: memory of past targets. They found NO rate that alone gives full generalisation. PARTS READ: https://arxiv.org/abs/1508.06854. This is the closest parent of the peak and warns that what rises may be memory, not principle.

Keskin and Zeevi 2018: drift at a critical rate may free a stuck learner. SUMMARY: https://scholars.duke.edu/publication/1363469

NOT FOUND: the curve for a society that chooses its own pots. That matters only if the curve departs from the one predicted by 'number of pits times pots per pit'.

**A FLOOR UNDER LIFE LENGTH: below some life length, passing on beliefs stops gathering principles however many people are added, while raw pots keep working.** *partly known*

As worded, 'however many people are added' cannot be a general law. It describes one way of writing the belief.

AGAINST THE WORDING. Sharifnassab, Salehkaleybar and Golestani, NeurIPS 2019: with a bounded number of samples per machine, a cleverly built one-shot message still drives the error to zero as machines are added. ABSTRACT READ: https://arxiv.org/abs/1911.00731. That setting has one shared problem and no private hidden pits, so it does not settle Craft, but it shows a floor can belong to the message and not to the data.

FOR THE FLOOR IN SIMPLE METHODS. Zhang, Duchi and Wainwright: averaging has an error term that depends only on samples per machine, and matches a central learner when machines number at most the square root of all samples. ABSTRACT READ: https://arxiv.org/abs/1209.4129

SHORT AND LONG LIVES. Kong and colleagues 2020 ask whether many small tasks can replace big ones: yes, if some medium-sized tasks above a threshold exist. ABSTRACT READ: https://arxiv.org/abs/2002.08936. A follow-up lowers the needed size to about log k. SUMMARY: https://arxiv.org/abs/2006.09702

BELIEFS AGAINST RAW EXAMPLES. Farquhar and Gal: using each posterior as the next prior fails in realistic continual learning once it is approximate. ABSTRACT READ: https://arxiv.org/abs/1902.06494

IN CULTURE. Mesoudi 2011: finite learning time can cap cumulative culture. SUMMARY: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3068160/

NOT FOUND: a measured crossover between belief and raw data, at equal message size, in a non-linear hidden process with private hidden conditions. Useful as a boundary for the Testament, weak as a headline.

**TWO FATES: with the same people and pots, a village that starts with principles keeps them and one that starts without never finds them, with a band of expiry rates where both are stable.** *partly known*

That learners who choose their own evidence can stay wrong for good is well established. That this happens to a society's knowledge of a mechanism, with both states stable over a range of expiry, I did not find.

Kaji, Kandori and Yamamoto, November 2026: a Bayesian with a CORRECT model who chooses actions from its belief generally fails to learn, and tight priors near a wrong equilibrium stay there. ABSTRACT READ: https://arxiv.org/abs/2611.39026. This is now the main parent and was missing. It explains one fate without any society.

Rich and Gureckis 2018, learning traps: stable false beliefs despite long experience. SUMMARY: https://www.gureckislab.org/papers/ref/rich2018limits. Later work in this line finds that learning from others can help people ESCAPE such traps, which argues against the claim. SUMMARY: https://escholarship.org/content/qt455464gz/qt455464gz.pdf

Derex and colleagues 2019: inherited inaccurate theories narrowed later exploration and harmed understanding, in people. SUMMARY: https://www.nature.com/articles/s41562-019-0567-9

Sterman and Wittenberg 1999: path dependence among scientific paradigms, by simulation. SUMMARY: https://ideas.repec.org/a/inm/ororsc/v10y1999i3p322-341.html

Retraining on data shaped by one's own decisions can have several stable ends fixed by the start. SUMMARY: https://arxiv.org/abs/2107.00055

Closed pits keep forcing new evidence on the village, so I expect convergence. Of the four this has the highest value if true and the lowest chance.

## What the sceptic demands

- MORE VALLEYS, OR A LARGER THRESHOLD. From the recorded intervals (12 valleys) I estimate a paired spread of about 0.24 at 1,500 pots and 0.18 at 15,000. With 48 valleys the interval would be about +-0.07 and +-0.05, so a 0.05 threshold cannot be decided for modest effects. The new score, opening food, may vary less: measure its spread on tuning valleys first, then fix the number of valleys.
- REPAIR THE MEASURING DEVICE. The fitter merges repeats and caps what they can teach (variance floor 0.05 squared). Vary that floor, and add at least two other learners: one that does not merge repeats and one that is not told the form. Otherwise the result may describe the fitter, not the pots.
- SEPARATE 'THE POTS DO NOT CONTAIN IT' FROM 'THE FITTER DID NOT FIND IT'. Report how many random starts agree, and a direct measure of information in the pots about the 78 numbers (for example expected posterior uncertainty near the truth). Show it predicts the food result.
- STRONGER SIMPLE RIVALS THAN A COUNT. Predict knowledge from distinct pots, number of pits, pots per pit, spread over treatments and strengths, order pairs covered, and share of good against bad results. Fit on some valleys, freeze, test on others.
- CHANGE COPYING ALONE. Copying also changes food, deaths, population, time needed to reach n pots, and which pits are open. Give all arms the same pits and pots per pit in the offline test. Add a village that copies recipes from randomly chosen, not successful, people: this separates sameness from the pull towards good food.
- GOOD POTS AGAINST VARIED POTS. Random recipes mostly fail, the village's mostly succeed. Include a set equally varied but as successful as the village's, and one equally narrow but unsuccessful. Test on good recipes as well as odd ones, because 'understanding' may be needed only near good food.
- REPORT BOTH EQUAL POTS AND EQUAL TIME. A copying village may produce more pots per tick. If it does, its lower lesson per pot may be repaid. The exchange rate must include this.
- THE EXCHANGE RATE ITSELF. For every share of copiers: food during the run, then food of a newborn generation that inherits the knowledge, at unseen pits. State the horizon at which the lost food is repaid, or say that it never is.
- FOR THE ODD COOKS: compare with everyone varying a little more at the same cost, with odd cooks who choose the most informative pot, and with the shared net and watching village. Tune every arm with the same budget. Without equal tuning I would reject.
- FOR THE EXPIRY CURVE: predict the peak beforehand from the tasks-against-samples trade-off, include the valley without principles, and include a recipe library read by blending. The claim must be the deviation from the prediction, not the existence of a peak.
- A NULL WORLD, where treatments act differently at every pit, in every figure. No 'gain in principles' may appear there.
- MORE THAN ONE WORLD: a linear world with a calculable answer, plus one the authors did not design. Within Craft, vary the sharpness of regimes, the number of treatments and the noise.
- FROZEN CLAIMS ON FRESH VALLEYS, with the first look on 12 valleys reported as exploratory and those valleys left out.
- READ IN FULL BEFORE CLAIMING NOVELTY: Jia and colleagues 2019; Rendell and colleagues 2011; Schweighofer and colleagues; Le (arXiv 2611.06022); Cioba and colleagues 2022; Kouvaris and colleagues 2017; Kaji, Kandori and Yamamoto 2026; both Roberts-Gaal papers. I could not open Nature, PubMed Central or eScholarship from here.

## What we must not claim as new

- 'A village has enough data where one life has not.' Proved for linear shared structure (Aliakbarpour and others, COLT 2024) and familiar from distributed Bayesian inference. In Craft it is a condition of the world, not a discovery.
- 'Beliefs written one death at a time equal all the pooled data.' This is posterior passing (Beppu and Griffiths 2009) and online empirical Bayes; learning a prior from task to task is also known for bandits (https://arxiv.org/abs/2107.06196). Our own review already says so.
- 'Inheriting general knowledge helps a society of simple learners.' Shown by Yaman, Tian and Lindstrom (PNAS 2026) in a fixed world.
- 'Principles beat recipes when the world changes', stated in general. Roberts-Gaal and Cushman (2023) answer a version of it, seen only in summary. Only the shape of the curve, the rise in real knowledge and the comparison with a blended library could be ours.
- 'Generations beat one long life.' Cook and others, NeurIPS 2024.
- 'Societies improve without understanding.' Derex and others 2019 for people, disputed by Osiurak and others 2021.
- 'Diversity helps a group explore' or 'too much sharing hurts'. Old and well covered: March 1991, SAPIENS 2022, concurrent reinforcement learning 2018, bandit social learning 2026.
- 'More varied tasks turn memorising into generalising.' Known for in-context learning (Raventos and others 2023; Nguyen and Reddy 2025; Wurgaft and others 2025, https://arxiv.org/abs/2506.17859). Our curve would be the same family in a society that makes its own data.
- 'Being told the form helps a great deal' and 'general nets miss a hidden chemistry'. Alchemy (2021) shows both for single learners. Experiment 1 is a necessary gate and not a headline, whichever way it ends.
- 'A good score does not prove understanding.' Vafa and others 2025; Kumar and others 2021.
- 'Simple methods beat elaborate ones.' Reported in several fields. Our eight losses are honest evidence and fit a known pattern.
- 'A smaller message can ruin a chain, with a sharp threshold.' Prystawski, Arumugam and Goodman 2025. Repeating it in Craft would be a replication.
- 'Principles survive a plague better than recipes', or the reverse when pits close. In Craft this follows almost directly from how the world is built. Use it as a check, not as a finding.
- A new name for the village, the object or the mind. More cognitive layers are not new in themselves either; they would need to beat the watcher, the shared net and the blending library first.
- LIMITS OF THIS JUDGEMENT. I read DESIGN.md, the lab README and testament.md. For the literature I relied mainly on the list supplied, plus about a dozen general searches and a few abstracts through the fetch tool; I read no paper in full. Sites blocked for me: quillienlab.github.io and the Columbia author page. A 2026 agent model of social recombination by Whitaker and others is therefore unread. Before any claim of novelty, read in full: Roberts-Gaal and Cushman 2023, Prystawski, Arumugam and Goodman 2023, Prystawski, Frank and Goodman 2026, Keskin and Zeevi 2018, and March 1991. The chances given are my judgement, not calculations.

All works with links, and what each search agent left open: [novelty_search.json](novelty_search.json).
