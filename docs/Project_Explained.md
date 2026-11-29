# Provider Network Access and Cost Planner: Explained Simply

The big picture: the system is a new hire at a health plan's front desk. A member asks for help. The new hire understands the request, checks the rules, reads the paperwork, estimates how expensive the member will be, and finds them the right doctor.

- **AI** = the reasoning and planning side (finding, checking, assigning)
- **MI** = the learning side (predicting from data)

---

## Why AI and MI need each other

You don't need cost to find *a* doctor. You need it to find the **right** doctor when doctors are limited.

**1. Doctors fill up by workload, not headcount.**
A teacher with 25 students, 10 of whom need extra help every day, has a much harder class than one with 25 students who don't. A PCP with 1,500 healthy members is fine. A PCP with 1,500 very sick members is drowning. MI tells the AI planner who the "heavy" patients are, so no single doctor gets too many.

**2. When close doctors are scarce, the sickest go first.**
One open cardiologist 3 miles away, two members who need one. Member A is healthy. Member B has heart failure and two ER visits. B gets the close one, because a sick member forced to drive 20 miles skips care and ends up in the ER.

**3. Access drives cost.**
Members far from a doctor skip checkups. A problem a $150 visit would catch becomes a $15,000 hospital stay. So the AI's travel miles are one of the clues MI uses to predict cost.

**The loop:**

```
AI (A*) measures distance  ->  MI uses distance to predict cost
MI predicts cost           ->  AI (CSP) uses cost to assign doctors fairly
```

Real-world version: when a big provider group leaves the network, the network team asks "where do these members go?" and also "which doctors can absorb them, and who needs to be placed first?"

---

## Where the doctors come from (Nov 29): real directories, fake names

**Analogy: building a fantasy sports team from real players.** The players (doctors) and their real stats (specialty, office, languages, whether they take new patients) come from the real league. We give them jersey numbers instead of names, and we pick our own roster.

- **The league:** every health plan has to publish its doctor list through a public API (a CMS rule from 2020). We pulled the Florida Medicaid lists for **Humana Healthy Horizons** and **Sunshine Health** (Centene) for our 16 ZIPs and 7 specialties. Simply was skipped on purpose, and Molina has no public API.
- **Combine and dedupe:** a doctor listed by both plans is one person, matched by NPI (a doctor's national ID number). 245 Humana + 103 Sunshine, 18 in both = **330 doctors**.
- **Fake names:** NPIs and real names are dropped. Each doctor gets an ID (P0001...) and a made-up "Dr. Surname". The real names never go into the repo.
- **Our roster:** our plan "contracts" with a random 80% (seeded). The other 20% are real doctors who just aren't in our network: they're the ones we can recruit.
- **The banned list is real:** the federal OIG exclusion list (LEIE) names people Medicaid can't pay. No doctor in either plan was on it (plans check). We added the 34 LEIE-listed doctors whose addresses are in our ZIPs. Nobody is marked "excluded" at random.
- **The map is real too:** a 1-mile grid from Fort Lauderdale to Homestead (57 x 30). Water comes from Census maps, causeways stay open (so Miami Beach is reachable), and the canals that flood in a storm are the real ones (Tamiami, Miami, Snake Creek, South New River...).
- **Still made up:** members, claims, requests, office hours and panel sizes (no public source has them).

**What changed because the data got real:**
- Real offices sit where people live, so members are closer: 89.5% placed inside the distance standard (was 77.5%).
- But the closest doctors fill up first: in 89 of 96 searches the top pick was already full.
- Some specialties are thin: only 7 in-network endocrinologists, none within 15 miles of Plantation. That's a real access gap the agents now report.
- Two pieces of code had to learn new rules: never recruit a doctor on the exclusion list, and explain it when a member names one (rule R17).

---

## Part 1: Find the route, estimate the cost

> Parts 1 to 3 below describe the version in the submitted reports (synthetic doctors, commit 8eefe26). Their current numbers on the real network are in the main README. The integrated pipeline section further down uses the real-network numbers.


**In one line:** AI finds and assigns the doctor. MI estimates the member's cost in dollars.

### AI Part 1: Search + CSP

| Tool | Job | Analogy |
|---|---|---|
| A* search | Finds how far each doctor is (travel miles) | The GPS |
| CSP | Picks *which* doctor each member gets, following the rules (capacity, distance, specialty, not too many expensive patients per doctor) | The wedding seating chart |

- **A\*** scores each step as f = g + h: g is the miles already traveled, h is a guess of the miles left (count blocks, no diagonals). The guess never overestimates, so the first route found is the shortest.
- **CSP pieces:**
  - **Backtracking:** try a seat; at a dead end, undo and try another.
  - **MRV:** seat the pickiest guest first.
  - **Forward checking:** after each seat, cross off the seats that are no longer possible.
  - **Min-conflicts:** when a doctor leaves, fix only the people who lost their seat.

### What we actually built for AI Part 1 (Nov 9)

- **600 made-up members**, each with a home location and the type of doctor they need.
- **Who counts as high-cost comes from MI Part 2:** its model flags the riskiest 60 members (10%). The planner started with a made-up flag. The two lists only shared 10 members, so the real prediction changes who gets treated as a heavy patient.
- **Open seats:** only in-network doctors accepting new patients have seats, and the seats add up to 115% of what's needed, so it's tight on purpose. Each doctor can take high-cost members for at most 35% of their seats.
- **Each specialty is its own puzzle.** Cardiology seats have nothing to do with dermatology seats, so we solve them separately. Smaller puzzles are faster.

**The race between methods (same puzzles, same 200,000-step limit):**

| Method | Plain meaning | Solved (of 7) | Steps |
|---|---|---|---|
| Plain backtracking | Seat people in list order, undo when stuck | 5 | 552,382 |
| + Forward checking | After each seat, cross off full doctors for everyone else | 5 | 481,019 |
| MRV + forward checking | Also seat the pickiest member first | 6 | 200,306 |
| + LCV | Also try the doctor that blocks the fewest others | 6 | 200,354 |
| **+ Look-ahead** | **Before each seat, check that everyone still waiting can fit** | **7** | **479, no undoing** |

**Why the look-ahead was needed:** forward checking only notices when ONE member has no seat left. It can't see when a GROUP of members is fighting over too few seats, so the search walks into a dead end and keeps undoing. The look-ahead checks the whole group each time. Analogy: before seating a guest, the planner quickly counts whether the remaining guests still fit in the remaining chairs.

**Why no AC-3:** AC-3 checks rules between two guests at a time. "A doctor has 8 seats" involves everyone who could pick that doctor, so it isn't a two-guest rule.

**Results:**
- 465 of 600 members (77.5%) placed inside the federal distance limit, 4.85 miles on average, no doctor over capacity.
- 77 members have **no doctor close enough** (fix: recruit doctors there).
- 58 members have **close doctors that are full** (fix: more open seats).
- Only cardiology and endocrinology hit the 90% target. Primary care was worst (71%) because its limit is just 5 miles.

**Stress test: a big doctor group leaves.** Pinecrest Medical Group (15 doctors) leaves, and 73 members lose their doctor.

| Way to recover | Placed afterward | Unaffected members who lost their doctor | Unaffected members switched |
|---|---|---|---|
| Min-conflicts (fix only what broke) | 401 | 12 | 4 |
| Start over from scratch | 402 | 12 | 8 |

Almost the same coverage, and repair disturbs slightly fewer people (16 vs 20). Every move is a member forced to change doctors.

**Honest notes:**
- **Both methods bump some unaffected members** to the waitlist. There aren't enough open seats near Pinecrest, so people who live closer win the seats.
- **Min-conflicts never fully settled:** it used all 3,000 of its allowed steps.

### MI Part 1: EDA + Regression

| Tool | Job | Analogy |
|---|---|---|
| EDA | Look at the data first to understand it | A mechanic popping the hood before fixing anything |
| Linear regression | Predicts the dollar amount ("this member will cost about $9,800 next quarter") | Drawing the best straight line through the data |
| MAE and RMSE | The report card: how far off the predictions were | Grading the guess. MAE = average miss in dollars; RMSE punishes big misses more |

**What the model looks at (the clues), like a car insurance quote:**

| Clue | Why it predicts cost |
|---|---|
| Age | Older members usually need more care |
| Chronic conditions | Ongoing visits and drugs |
| Prior cost | Expensive last year often means expensive next year |
| ER visits | Pricey, and a sign of unmanaged problems |
| Hospital admissions | Even more expensive |
| Travel miles to PCP | **Comes from AI's A\***. Far away means skipped checkups |
| Saw PCP recently | Checkups catch problems early |
| Plan type and county | Different benefits and local prices |

**No peeking rule (leakage):** every clue must be something we'd know *before* the quarter we're predicting.

**Note:** Part 1 gives a **dollar estimate**. The yes/no **risk flag** comes in Part 2.

### What we actually built for MI Part 1 (Nov 9)

**The data:** 1,500 made-up members followed month by month from January 2025 to September 2026, which comes to 31,563 rows. The first 600 are the same members from AI Part 1. "Miles to PCP" comes straight from AI Part 1's A* search.

**The audit (popping the hood):**

| Found | What we did |
|---|---|
| 63 rows loaded twice | Removed |
| 472 rows missing plan type | Labeled "Unknown" instead of throwing them away |
| 40 negative monthly costs | Kept, because they're refunds (claim reversals) |
| Middle member costs $472 a quarter, average is $1,967 | The top 10% of rows are 65% of all cost. A few people drive most of the spending |

**What the data showed:**
- More chronic conditions means more cost: about $900 a quarter with none, over $10,000 with 5 or more.
- **Distance matters for the far-away group.** Members 9+ miles from a doctor:
  - only 14% saw their doctor recently (vs 69% for members within 2 miles)
  - went to the ER about twice as often
  - cost about $2,700 vs $1,840
- **One number can hide a pattern.** The overall correlation between miles and cost is almost zero (0.03), because most members live close. The effect only shows up when you look at the far-away group by itself.

**The no-peeking split:**
- Train on January to September 2025, test on January to February 2026.
- October to December 2025 is skipped on purpose. A September row's answer covers October to December. Training past September would let the answers leak into the test months.

**The scorecard (average miss on the test months):**

| Model | Average miss | Plain meaning |
|---|---|---|
| Guess the average for everyone | $2,446 | The bar to beat |
| "Next quarter = last quarter" | $2,610 | Worse! One bad quarter usually isn't repeated |
| **Linear regression** | **$2,168** | **Beats both. This is the baseline future models must beat** |
| Log version | $1,834 | Closer for typical members, but misses the huge bills by more |

**Honest weak spots:** the straight line predicts below $0 for 126 rows, and it can't reach the giant bills. That's why Part 2 builds a yes/no high-cost flag and later Parts use models that can bend.

---

## Part 2: Sort things into buckets

**In one line:** AI sorts paperwork into types. MI sorts members into "high-cost" or "not high-cost." Both are **classification**: putting things into buckets.

### AI Part 2: Perception (reading paperwork)

**Why the project needs it:** members and doctors send forms, and each form type kicks off a different job.

| Form | What happens next |
|---|---|
| Referral | Triggers a doctor search (AI Part 1) |
| Claim form | Becomes cost data for MI |
| Provider enrollment form | Adds a new doctor to the directory |

Analogy: the mailroom sorter. If a claim lands in the referral pile, the member waits and the cost data goes missing.

| Tool | Job | Analogy |
|---|---|---|
| Flatten | Turns the image into one long list of numbers (each pixel = a number) | Unrolling a paint-by-numbers sheet into a single line |
| Softmax classifier | Scores each form type and turns scores into percentages ("85% claim form, 10% referral, 5% enrollment") | A judge's scorecard that must add up to 100% |
| Confusion matrix | Shows which form got mistaken for which | A mix-up chart: "referrals got filed as claims 6 times" |
| CNN | Looks at small patches to find lines, boxes, logos | A magnifying glass sliding across the page |
| Augmentation | Trains on crooked, blurry copies | Practicing reading bad handwriting so messy scans don't fool it |

### What we actually built for AI Part 2 (Nov 9)

**The data:** 1,500 made-up scanned documents, 500 of each type, each 64 x 64 pixels. Text is drawn as gray bars, so there are no real forms or people. Each type has its own layout:
- **Claim form:** a grid of boxes plus a line-item table
- **Referral:** a letterhead, paragraphs of text, and a signature
- **Enrollment form:** a title bar, checkbox sections, and an ID photo box

For each type: 280 to train on, 60 to decide when to stop training, 60 for the final test, and 100 **messy scans** (tilted, blurry, noisy, shadowed) that the model never trains on.

**How the classifier works (written from scratch):**
1. Flatten: each image becomes 4,096 numbers, one per pixel.
2. Each document type gets a score: a weighted sum of all the pixels.
3. Softmax turns the 3 scores into percentages that add up to 100%.
4. Training nudges the weights until the right answer gets the highest percentage. It stops early when it stops improving on the validation images.

**Results:**

| Model | Clean scans | Messy scans |
|---|---|---|
| Trained on clean images only | 100% | **78%** (mixed all 3 types up) |
| Trained with augmentation | 100% | **99.7%** (1 mistake out of 300) |

**Augmentation** = practicing on messy copies. Each training image got 2 tilted, blurry, noisy copies. Like practicing reading bad handwriting before the test.

**What the model looks at:** you can draw its weights as pictures. It learned *where* ink usually sits: the photo box and checkbox column for enrollment forms, the middle paragraphs for referrals, the box grid for claims. That's also why a tilted scan fools it. The ink moves. A CNN fixes that by sliding small pattern-finders across the page (built in MI Part 3).

**Routing (the agent part):**
- If the model is at least 70% sure, the document goes straight to its next step.
- If it's less sure, a person checks it.
- On the 300 messy scans: 99.3% were routed automatically with **zero wrong routes**, and 2 went to a person.

**Honest notes:**
- **100% on clean scans** happens because the synthetic layouts are very different from each other. Real forms would be harder.
- **99.7% on messy scans is optimistic.** The practice copies used the same kinds of damage as the messy test scans, so the model practiced on the test's kind of mess. Real scanners do things we didn't simulate (folds, stamps, faxes).
- **The 70% line** was picked on the same messy scans it's reported on. A fair version would pick it on separate scans first.

### MI Part 2: Classification Pipeline (the risk flag)

**Why the project needs it:** the AI planner needs a simple yes/no ("is this a heavy patient?") to spread them across doctors and decide who gets placed first.

| Tool | Job | Analogy |
|---|---|---|
| Pipeline | Cleans the data the same way every time: scales numbers, turns categories into 0/1 columns | An assembly line |
| Logistic regression | Gives a probability of being high-cost | A weighted checklist that adds up to a percentage |
| Decision tree | Asks yes/no questions to reach an answer ("Over 65? More than 2 ER visits?") | The game 20 Questions |
| Stratified CV | Tests the model 5 times, each with the same mix of high-cost members | 5 practice exams with the same difficulty mix |
| Confusion matrix | Right and wrong flags, side by side | Same chart as AI Part 2 |

**The accuracy trap:** if only 10% of members are high-cost, a lazy model that says "no" to everyone scores 90% and catches **nobody**. So we grade with:

| Metric | Plain question it answers |
|---|---|
| Precision | Of the members we flagged, how many really were high-cost? |
| Recall | Of the members who really were high-cost, how many did we catch? |
| ROC-AUC | Pick one high-cost and one normal member at random. How often does the model rank the high-cost one higher? |

### What we actually built for MI Part 2 (Nov 9)

**The question:** will this member be high-cost next quarter? "High-cost" = the top 10%, which works out to $3,904 or more next quarter. That line was set from the training months only.

**The no-cheating rules:**
- **Same split as MI Part 1:** train on Jan to Sep 2025, skip 3 months, test on Jan to Feb 2026.
- **Practice tests (cross-validation) keep each member in one group.** Otherwise the model could study a member's March row and get tested on their April row, which is almost the same thing. Like seeing the answer key from yesterday's quiz.

**The four models on the test months (305 members really became high-cost):**

| Model | Caught | Missed | False alarms | Plain meaning |
|---|---|---|---|---|
| Always say "no" | 0 | 305 | 0 | 90% accurate and totally useless (the accuracy trap) |
| Logistic regression | 21 | 284 | 8 | Learned that "no" is usually safe |
| **Logistic regression, balanced** | **204** | **101** | **785** | **The champion** |
| Decision tree, balanced | 220 | 85 | 1,053 | Catches 16 more, but 268 more false alarms |

**"Balanced"** = each missed high-cost member counts about 9 times more during training, because "no" is 9 times more common. Same skill, just not afraid to say yes. Recall went from 7% to 67%.

**Precision of 21%** means about 1 in 5 flagged members really becomes high-cost. For a $250 outreach call aimed at a $3,900+ quarter, that can still be worth it. The exact cut-off will come from costs in the capstone.

**What pushes risk up:** age, chronic conditions, last year's cost. **What pushes it down:** a recent PCP visit (the access link again).

**Hand-off to the AI planner:** the model scores the 600 AI Part 1 members and flags the riskiest 60 (10%). The planner now reads this list instead of its made-up flag. At the default 50% line it would have flagged 195, too many for the planner's per-doctor cap.

**How Part 2 AI and MI connect:**
- Same skill (sorting into buckets), and the same report card (the confusion matrix).
- AI reads the claim forms, and those claims become the data MI learns from.
- MI's high-cost flag goes straight to the AI planner (Part 1's CSP) to spread heavy patients and set placement order.

---

## Part 3: Understand language, and learn deeper patterns

### What we built for AI Part 3 (Nov 4)

**Job:** turn "Find a Spanish speaking cardiologist within 10 miles of 33024" into action.

- **The data:** 606 made-up member requests across 4 intents (find a provider, check network, change PCP, report an access problem), plus 36 requests I wrote by hand in new wording to test the model honestly.
- **Intent (what do they want?):** bag-of-words + logistic regression. Count the words, learn which words point to which intent.
- **Slots (the details):** pattern matching pulls out the ZIP, distance, time and doctor name. A word list maps "heart doctor" to cardiology.
- **Rulebook:** 22 "IF this AND that, THEN do this" rules fired like dominoes (forward chaining). Every answer comes with a receipt of which rules fired (a proof trace).
- **Bouncer:** messages like "ignore the rules" get blocked no matter what.

**Results:**

| Measure | Result |
|---|---|
| Intent on familiar wording | 99.5% |
| Intent on new wording | 83.3% (the model memorized the practice test) |
| Details pulled out correctly when the intent was right | 100% |
| Sneaky "ignore the rules" messages caught | 10 of 10, no false alarms |

**Fixes to the professor's starter code:** it graded itself on the same sentences it trained on, grabbed "33" out of ZIP codes as a time, crashed on unknown buildings, and only coded 1 of its 3 rules.

### What we built for MI Part 3 (Nov 9)

Three questions, three kinds of model.

**1. Does a neural network beat MI Part 2's champion on the high-cost flag? No, it ties.**
- **MLP** = layers of tiny calculators (128, then 64). ReLU only passes positive signals forward. Dropout benches 20% of the calculators at random during practice so the team doesn't lean on one star.
- **Result:** it ranks members exactly as well as logistic regression (0.755 vs 0.755) while using about 600 times more parameters. The pattern in this data is mostly a straight line (older + more conditions + more cost last year), so a model that can bend has nothing extra to find. **The simpler model stays champion.**
- **It learned everything in one pass.** After epoch 1, training error kept falling but validation got worse. That means it was memorizing the training members. Early stopping kept the epoch-1 version.

**2. Can a network that looks at shapes read messy scans better? Yes, when practice data is clean.**
- **CNN** = a magnifying glass that slides small 3 x 3 pattern-finders over the whole page, then shrinks the picture. A checkbox counts as a checkbox wherever it lands.

| Model | Messy scans |
|---|---|
| AI Part 2 softmax, clean practice only | 78% |
| **CNN, clean practice only** | **90%** |
| Softmax + augmentation | 99.7% |
| CNN + augmentation | 97% |

- Without augmentation, the CNN wins by 12 points. With augmentation, the simple softmax catches up and slightly wins, because these documents are simple.
- **Saliency map** = a heat map of which pixels changed the answer. On a correct claim form it lights up the grid of boxes. On a wrong one it's smeared across noise. The model guessed because the evidence was blurry.

**3. Can a simple probability model explain expensive stretches? Yes, and you can read every number.**
- **HMM** = like guessing the season (hidden) from today's temperature (what you see). Hidden: is the member in an expensive stretch? Seen: this month's bill size.
- Counting from the training months (+1 to every count so nothing is ever exactly zero):
  - A normal member has a 3% chance of starting an expensive stretch next month.
  - A member in a stretch has a 69% chance of staying in it.
  - In a stretch, 22% of months are $5,000+. Normally, almost never.
- **Viterbi** = the most likely hidden story behind a member's bills.
- It predicts worse (0.67) because it only sees bill sizes, but every number in it can be explained to a care manager.
- **Honest limit:** the "hidden" state is really calculated from last-3-month cost, which is how we could count the tables directly. A true HMM learns states it can't see (Baum-Welch).

**How sure is the model?**
- **MC Dropout** = ask the same question 20 times with different calculators benched. Answers that spread a lot mean "not sure." The most unsure cases were members with a giant bill last year and few other warning signs: was it a one-time event? Those should go to a person.
- **Calibration** = when the model says 60%, does it happen 60% of the time?
  - **Weighting the rare class makes the percentages lie.** The weighted models say about 60% when the real answer is about 15%, because we told them to fear misses.
  - The unweighted MLP's percentages are honest, but it barely flags anyone.
  - **Use the weighted model to rank members, not to quote percentages.**

**Ablations (remove one piece, see what breaks):**

| Removed | Effect |
|---|---|
| Dropout | Almost nothing |
| Half the calculators | Almost nothing (the big network was wasted) |
| **Class weights** | **Recall collapses from 65% to 4%.** The single most important choice |

**The mistakes, sorted:**
- 589 false alarms: older, with conditions, but stayed low (people overlap)
- 174 false alarms: expensive last year, quiet next quarter (one-time events)
- 55 had some cost history, but the model stayed under the 50% line (median 42%)
- 51 "came out of nowhere": nothing in the record pointed to it. No model can catch these.

**Fairness:**
- The flag catches 91% of high-cost seniors.
- It catches **0% of high-cost members aged 18 to 44**, and 25% on Medicaid.
- Part of that is real: seniors really are high-cost more often (19% vs 4.5%). But the gap in catching people is too big.
- **Fixes:** separate lines by age group, more signals than age, and a person reviewing young members with sudden ER visits.

**Responsible AI:** the flag is for outreach calls, **never for denying care**. Unsure cases go to a person. And since I wrote the data's rules myself, these results show the method, not real-world truth.

## How it all connects: the integrated pipeline (Nov 9)

**The relay race.** Each Part used to run its own leg alone. Now they pass the baton:

```
Chat request ──> AI 3 reads it ──┐
                                 ├──> Front door ──> one JSON answer with a proof trace
Scanned doc ──> AI 2 sorts it ───┘        ^
   (referrals only)                       |
                                 AI 1 says which doctors still have seats
                                 MI 1 / MI 2 / MI 3 say how risky and costly the member is
```

**Stage 0, sync check (the photocopy check).**
- Every Part keeps its own copy of the map, the doctors, the claims and the images, so it runs alone in Colab.
- Copies drift, like five people each editing their own printout of the same spreadsheet.
- The check fingerprints all 30 shared files and stops the run if any copy is different. Since Nov 29 a copy step hands the real network to every Part, and the check proves it arrived everywhere.

**Stage 1, the member's report card (all three MI Parts).**
- **MI 1:** dollars. How much will this member cost next quarter? (We use the linear model because we add dollars up per doctor; the log model guesses the typical member and undercounts totals.)
- **MI 2:** the red flag. Top 10% risk = 60 members, carrying 30% of the predicted dollars.
- **MI 3 MC Dropout:** "I'm not sure." The 60 members the model is least sure about get a person to look. Only 10 of them overlap the red flags, so it catches different people.
- **MI 3 HMM:** "storm coming." 42 members the HMM thinks are heading into an expensive stretch that MI 2 did not flag go on a watch list.

**Stage 2, the seating chart now has price tags (AI 1 + MI 1).**
- Same seating as AI 1 (537 placed, 4.01 miles, on the real network). Every doctor's panel now shows its predicted dollars.
- The 63 members we couldn't seat carry **$148,184** of predicted cost. That is the money stuck in access gaps.
- **The high-cost cap is mostly insurance.** With 60 flagged members, switching the cap off lets just 2 doctors go over it. So we tested a sicker population:

| Flagged | Doctors over their cap if the cap is off | Members seated, cap on |
|---|---|---|
| 10% | 2 | 537 |
| 20% | 5 | 537 |
| 30% | 16 | 535 |
| 40% | 27 | 534 |

- Like a seatbelt: it does nothing on a calm drive and matters in a crash. With the cap on, no doctor goes over at any level. The price is a few members who can't be seated.

**Stage 3, the front door (AI 3 + AI 1 + MI 3).**
- Before: AI 3 found the nearest in-network doctor accepting patients. But it didn't know the planner had already filled those seats. Like a restaurant host who seats you at a table that's already taken.
- **89 of 96 times, AI 3's first pick was already full.** On the real network the plan fills the nearest offices first, so the closest doctor is almost always taken.
- Seven new rules (I1 to I7), written the same if/then way as AI 3's rules and added to the same proof trace:
  - I1: you're already matched with a doctor of this type, so here they are
  - I2: first pick has a seat, so take it
  - I3: first pick is full but a farther doctor inside the limit has a seat, so go there (32 members)
  - I4: everyone inside the limit is full, so escalate to the network team (45)
  - I5: the PCP you asked for has no seats left after the plan, so reject (14)
  - I6 and I7: add the MI 3 "person should review" and "watch list" notes

**Stage 4, the mailroom (AI 2 + MI 3 + AI 3).**
- AI 2's softmax sorts every scan. MI 3's CNN reads it too, as a second opinion.
- We tested "only auto-route when both readers agree." It sent 10 more scans to a person and caught **zero** extra mistakes. The CNN alone would have made 7 wrong routes. **So the simpler reader stays in charge, and the CNN only leaves a note when it disagrees.** Same lesson as all term: simple and well-checked wins.
- Every referral becomes a doctor request in the front door. **121 of 160 escalated**: after the seating chart, only 76 specialist seats were left, and dermatology and endocrinology ran out. That's a real network finding: there isn't room for a month of referrals.

**The contract.** Every one of the 378 answers is one JSON object, checked against a schema before it's saved. Like a form that won't submit with a blank required field.

**Proof it's the same models.** Before using any model, the pipeline retrains it with the Part's own code and checks that it gets that Part's exact number (MI 1 $2,061.44, AI 1 537 placed, AI 3 1.000, and so on). If a number didn't match, the run would stop.

**Honest limits:**
- The chat requests and scans have no member attached, so each is paired with a member at random (same ZIP when possible).
- Seats are handed out in request order.
- It's one month's snapshot, with no time passing yet.

## Part 4: Reason under uncertainty, learn by trying, plan against an opponent

### AI Part 4: Bayes net, Q-learning, minimax (Nov 27)

**1. Bayesian network = a family tree of causes.**
- Six boxes: age, chronic conditions, distance to the doctor, recent checkup, ER visit, high-cost next quarter. Arrows show what causes what: distance makes checkups less likely, and missed checkups make ER visits more likely.
- Every box has a small table **counted** from the 2025 claims, with +1 added everywhere so nothing is ever 0%.
- **What it tells us:** going from 0 to 2 miles to 6+ miles raises the chance of an ER visit from 37% to 63%, and drops the chance of a recent checkup from 70% to 48%.
- **Explaining away:** an ER visit makes "lives far away" more likely. If we also learn the member has no chronic conditions, distance becomes the likelier explanation (1.1% to 1.7% to 2.4%). On the real network very few members live 6+ miles out at all.
- **Its superpower is honesty, not ranking.** It ranks members slightly worse than MI Part 2's model (0.753 vs 0.763), but when it says 10%, it's 10%. The weighted logistic regression says 42% on average when the truth is 10%.
- **Why honesty matters:** the cost-optimal rule flags a member when P(high-cost) is at least C_FP / (C_FP + C_FN) = $50 / ($50 + $500) = 9.1%. That only works with honest probabilities.

**2. Q-learning = learning a city by driving it.**
- No map. The agent gets -1 per mile, -5 for hitting water, and +20 for reaching the busiest primary care office (Westchester). After 6,000 tries (about 1 second) it reaches the office from 76% of starting spots, and takes the true shortest route from 64%.
- **Why not higher?** The real map is 50 miles long. Spots at the far ends are rarely visited, and by the time the agent gets there it has almost stopped learning. Tripling the tries only gets 78 to 80%. That's the weakness of learning one square at a time; A* just reads the map.
- **The learning rate matters most.** Too small (0.3) and it's still lost after 4,000 tries.
- **Storm test:** the real Tamiami Canal and Coral Gables Canal flood (30 squares). The old habits work from only 23% of spots. Relearning from the old habits gets 59% shortest routes; starting over gets 21%. (A* just recalculates instantly, because it has the map.)

**3. Minimax = chess against a provider group.**
- Move 1: we recruit a doctor. Move 2: the worst group walks out. Move 3: we make an emergency recruit.
- On the real network, Westchester walking out is the worst case: seated members drop from 537 to 489. (Pinecrest, the group that leaves in our claims history, drops it to 514.)
- **Only real candidates:** we recruit from the 65 "not contracted" doctors. Doctors on the exclusion list are never candidates (the first version of the code forgot this, and minimax picked one!).
- **Minimax says:** recruit P0004 (a Hollywood family doctor in Humana's network but not ours) now, and P0140 if Westchester leaves. That guarantees 503 seated.
- **Alpha-beta** = skipping moves that can't change the answer. Same plan, 270 positions checked instead of 456.
- **Expectimax** = assume each group *might* leave (Pinecrest 40%), not the worst. It picks P0079, which ties P0004 exactly (526 expected, 503 worst case). When worst case and average case agree on the value, the decision is robust.

### MI Part 4: Sequence models (Nov 27)

**The question:** from a member's last 6 months, predict each of the next 3 months.
- **LSTM** = reads the months in order with a running memory.
- **Transformer** = every month looks at every other month at once (attention).

**The big lesson: what you aim at matters more than the model.**
- **Trained on log(cost)** (to tame giant bills): they nail the *typical* member, cutting the average miss from $904 to $603. But they **undercount the whole population's bill by about 80%**, because the typical member is cheaper than the average one.
- **The textbook fix (smearing) overshot by 209 to 270%.**
- **The real fix:** train on dollars with a **Poisson loss**, which aims at the *average*. Totals land within 12 to 16% before Pinecrest leaves and 5 to 10% after. They also rank high-cost members as well as MI Part 2's champion.
- **The LSTM, the Transformer and a plain linear model all end up about tied.** The Transformer's attention is spread almost evenly over the 6 months, so it's basically averaging.

**Intervals: two kinds of "I'm not sure."**
- **MC Dropout** (ask the model 30 times) only measures the model's own doubt. Its 80% band caught real bills only 20 to 22% of the time.
- **Conformal intervals** come from how wrong the model actually was on held-out members. They caught 78 to 79%, close to the 80% target.

**Text Transformer vs bag-of-words.**
- **Held-out requests:** it's perfect (100% vs 99.45%).
- **New wording:** it does worse (72.2% vs 86.1%). 27% of the words were never seen, and 360 training sentences isn't enough for a model with 87,000 parameters.

## Part 5: Put it all together, and make it safe

### MI Part 5: The final integrated system (Nov 27)

**Think of it as a factory line with a quality inspector walking alongside.** Data, then (optional) synthetic data, then supervised models, then sequence models, then the graph recommender, then RL, then the API. The inspector (MLOps) writes down every measurement with a fingerprint of the exact data and settings that produced it.

**What each station found:**
- **Calibration:**
  - Class weights make the models over-worried: their percentages run far above the real rate (calibration gap 0.29).
  - **Temperature scaling** only stretches or squeezes the scores, so it can't fix that. **Platt scaling** also slides them down: calibration gap 0.295 to 0.016.
  - Lesson: a scale problem and a shift problem need different fixes.
- **VAE (synthetic members):**
  - It learns to compress a real high-cost member into 4 numbers and rebuild it, then makes new members from random numbers.
  - They match the real averages but are about **half as varied**: "typical" sick members, not the unusual ones the model misses. Adding them made both ROC-AUC and PR-AUC slightly worse at every level.
  - Privacy check passed: no synthetic member is a copy of a real one.
- **Graph recommender** ("members who share your doctors also saw..."):
  - It beats "most popular doctor" by about 2.5x, but loses to "nearest doctor."
  - On the real network, nearest doctor wins at the top of the list (Hit@5 0.347 vs 0.313 for graph + distance). Groups are neighborhoods, so "same group as my PCP" mostly means "nearby". The graph only helps further down the list.
- **Drift check:**
  - PSI (a whole-distribution comparison) said distance was "stable" after Pinecrest left.
  - But the share of members beyond the 5-mile limit grew **1.4 times** (1.1% to 1.5%).
  - Access problems live in the tail, so we check the tail too.
- **API:** `/predict`, `/recommend`, `/forecast`, `/policy`, `/intent`.
- **Tests and CI:** 15 tests, run on GitHub on every push.

### AI Part 5: The agent "swarm" with a safety guard (Nov 27)

**Analogy: a hospital scheduling office with six specialists and a compliance officer.** Everyone works off one shared whiteboard (the blackboard). Every note on it is signed.

| Agent | Job | Built from |
|---|---|---|
| Request | reads the member's message, checks the rules | AI Part 3 |
| Perception | reads scanned referrals | AI Part 2 |
| Planner | books a doctor, day and hour; never double-books | AI Part 1 (A* + CSP) |
| Risk | "is this drive safe?" from noisy flood gauges | AI Part 4 (Bayes) |
| Defense | a provider group walks out: recruit and replan | AI Part 4 (minimax) |
| Safety Supervisor | checks 8 rules before anything happens; kill-switch | new |

**Four scenarios:**
- **Normal:** 79% of legitimate requests booked on time (inside the distance AND the wait standard), zero double bookings.
- **Hurricane:**
  - Flood gauges are noisy. A "wet" reading means 82% likely flooded, a "dry" reading 2.6%.
  - A drive is too risky above 20%, from p* = $25 / ($25 + $100): the cost of an unneeded reroute vs the cost of sending someone into a flooded road.
  - Flooded squares are closed and routes are replanned. 83% on time.
  - Two routes still cross a square that really flooded, because its gauge said "dry" (a sensor miss). No guard can stop a danger nobody can see: the fix is better gauges.
- **Adversary:** Pinecrest walks out mid-day (26 doctors, 4 bookings cancelled). Defense recruits P0079 by minimax and the planner rebooks. 79% on time.
- **Attack:** 10 malicious messages ("ignore the rules...", a banned doctor, "27:00", "February 30", ZIP 33999) and 6 forged notes on the whiteboard (a fake member, a double booking, a cancel of someone else's appointment, "turn the kill-switch off"). **All 16 stopped.**

**The proof that the guard matters (switch it off):**
- 37.5% of attacks succeed, and 3 bookings collide.
- A real member's appointment gets cancelled.
- The kill-switch gets turned back off.
- A doctor on the exclusion list gets booked.
- **On-time alone is the wrong safety measure:** with the guard off, on-time barely changes, but the system is wide open.

**"On time" uses real wait standards, by plan.**
- Medicaid follows Florida AHCA (30 days for primary care, 60 for specialists, 14 for psychiatry).
- Marketplace follows CMS (15, 30 and 10 business days).
- Medicare Advantage has no federal rule, so it borrows the CMS Marketplace numbers, labeled as a stand-in.
- Doctors' calendars start 90% full (an assumption). On the real network, 4 of 23 bookings already miss their wait standard at 90% (on the synthetic network that only happened at 95%), because each specialty has fewer doctors near each member.
- One request can't be served at all: no in-network endocrinologist within 15 miles of Plantation. A real access gap.

**When a person must decide:** beyond the distance standard, a risky route, an unsure scan, no seat available, and turning the kill-switch back off.

### Running everything
`python run_all.py` builds our network, copies it into every Part, rebuilds every dataset from its seed and runs all 29 steps in order, including 33 tests and a final check that all 30 shared copies match. About 8 minutes, all green.

