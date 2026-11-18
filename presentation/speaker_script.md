# ECSE 552 Group 6: speaker script
Spoken time at 140 words a minute: Adnaan 5.1 min, Cher 3.1 min, Manuel 4.2 min; total 12.4 min of the 15.


## 1. Will They Solve It?
*Adnaan, about 20 s; 51 words, about 22 s spoken*

Hi everyone, we are Group 6. I'm Adnaan, and I'm presenting with Cher and Manuel. Our project asks a question every tutor faces: while someone is working on a problem, will they get there on their own, and how soon? We answer it from the way people search, step by step.

## 2. When should a tutor step in?
*Adnaan, about 50 s; 115 words, about 49 s spoken*

Tutors constantly decide when to step in. Research on cognitive tutors calls this the assistance dilemma: a hint that comes too early takes away the productive struggle, and a hint that comes too late leaves the learner stuck. That second pattern is called wheel-spinning, and it predicts disengagement. So the useful question is: after each move, how likely is this person to solve it on their own, and how soon? We study this on the Game of 24. You get four numbers, here 6, 6, 7, 10, and you must make 24 with all four. It is short, has an exact solver, and is a standard test of search for both people and language models.

## 3. Think-aloud turns a person's search into a graph
*Adnaan, about 1 min; 133 words, about 57 s spoken*

Our data come from Wurgaft and colleagues, CogSci 2025. 640 people solved ten puzzles each while thinking aloud. The speech was transcribed with Whisper, and Claude 3.5 Sonnet translated each transcript into a small program that builds a search graph: every node is the set of numbers left, every edge an operation the person tried, plus backtracks and subgoals. Here is a real attempt. After step 1 the person reached 3, 6, 6, which can still make 24. Then they went back and tried 6 divided by 6 and 6 minus 6, both dead ends, shown in pink. The authors described these graphs in aggregate, but as far as we know nobody has used them to forecast while an attempt is still going. That is our gap. Cher will take it from here.

## 4. Problem: after every step, forecast time to solution
*Cher, about 1 min; 139 words, about 60 s spoken*

We frame this as survival analysis. After every step t, the model gives the probability of solving exactly one, two, up to ten steps from now, or later. A tutor reads one number from it: the chance of solving within three steps, the median length of a solved attempt. The difficulty is that 46.5 percent of attempts time out. For those we only know that no solution came in the steps we saw, so a timeout is right-censored, not a failure. On the right are our five design constraints: use only past steps, learn from censored attempts, handle graphs of any size with no node order, give calibrated probabilities, and generalise to new puzzles, people and coders. The proposal turned them into three goals, G1 to G3, which we revisit at the end. Next, how we built the data.

## 5. 4,947 attempts become 27,136 leak-free snapshots
*Cher, about 1 min 10 s; 134 words, about 57 s spoken*

I built the data pipeline. We replicated the authors' exclusions exactly, which gives 4,947 attempts from 541 people on 199 puzzles; 46.5 percent time out. For every attempt we replay the coder's program and copy the graph after every operation, which gives 27,136 step-level snapshots. Two things matter here. First, leakage: the coded graph contains the answer, so each sequence stops before the step that reaches 24, and our tests check that no operation in any snapshot reaches 24. Second, safety: these programs were written by a language model, so we only execute code that passes a whitelist of graph-building calls. We split into five folds grouped by puzzle, so test puzzles are never seen in training, and separately five folds grouped by participant. The fold after the test fold is the validation fold.

## 6. Alternatives, and how every model is judged
*Cher, about 1 min 20 s; 165 words, about 71 s spoken*

We compare against seven alternatives, all trained and tested on exactly the same snapshots and folds. The simplest uses only the puzzle's difficulty. The trap-state lookup asks how often people in the same state went on to solve. Then three models on 16 hand-crafted graph features: logistic regression, Cox regression, and gradient boosting, with and without puzzle difficulty. The GRU reads simple per-step counts but sees no graph. Finally, a language model reads what the person has said so far; following the feedback, it is not Claude 3.5 Sonnet, which wrote the graphs. Every model is judged the same way. The C-index asks whether a model ranks who will solve sooner, using the censored attempts; AUROC scores the tutor's actual decision; ECE and Brier check whether the probabilities can be trusted. Steps from the same person are not independent, so, as the feedback asked, every interval comes from resampling whole participants a thousand times, and model differences are paired. Manuel will now present the model.

## 7. Our model: a graph-sequence survival network
*Manuel, about 1 min 40 s; 208 words, about 89 s spoken*

Our model has three learned parts, in blue. After every step we take the graph built so far and run three GINE layers: a graph isomorphism network that also reads edge features, such as the operation and how many retries. Sum aggregation makes it permutation-invariant and lets it handle graphs of any size, which is one of our constraints. Node inputs include whether 24 can still be reached from that state, from an exact solver. We pool the graph with the sum, the mean and the state the person is in now. A GRU then runs across steps, so it remembers the history of the search and only ever sees the past. The head outputs ten hazards: the chance of solving at each next step, given not solved yet. Training uses the censored likelihood. If an attempt was solved tau steps later, we maximise the probability of solving exactly then. If it timed out after c more steps, we only maximise the probability of not solving during those c steps, so timeouts teach the model without being called failures. Eight settings were compared on validation folds only and differ by just 0.002; every result averages three seeds, and a fit takes about 34 seconds on one CPU core.

## 8. Ties the strongest alternative, beats the other six
*Manuel, about 1 min 10 s; 142 words, about 61 s spoken*

Here is the main comparison: C-index on the left, AUROC for solving within three steps on the right. Filled markers are unseen puzzles, open markers unseen participants, with 95 percent participant-bootstrap intervals. On unseen puzzles our model reaches a C-index of 0.803 and an AUROC of 0.831. Against six of the seven alternatives the gain is clear, between 0.027 and 0.125 in C-index, and every paired interval excludes zero. The exception is gradient boosting on our 16 hand-crafted features plus puzzle difficulty. Against it we tie: the difference is +0.001, with an interval from −0.003 to 0.005. On unseen participants it is −0.003, again a tie. Where we are ahead is the quality of the probabilities: our Brier score is lower, 0.132 against 0.136, and that difference is significant. So G1 is met against six alternatives, but not against the strongest one.

## 9. Strong from the first step, and calibrated
*Manuel, about 45 s; 103 words, about 44 s spoken*

Tutors need forecasts early, so the feedback asked for performance by step position. On the left: after only one step, our model already reaches 0.774, against 0.681 for puzzle difficulty alone and 0.724 for the GRU that sees no graph. It peaks at step two and stays around 0.78 to 0.79 for longer attempts, level with gradient boosting at every position. On the right, calibration: the predicted chance of solving within three steps matches the observed rate across the whole range. The calibration error is 0.009 on unseen puzzles and 0.013 on unseen people, well under our 0.05 target, so G2 is met.

## 10. What drives the forecast
*Manuel, about 50 s; 135 words, about 58 s spoken*

To see what the forecast relies on, we retrained the model with one part removed; the plot shows how much C-index each removal costs, with paired intervals. Two inputs carry most of the signal: the graph encoder, worth 0.105, and the solver features that say whether 24 can still be reached from a state, worth 0.095. Next comes learning from timeouts: dropping them costs 0.060 and hurts calibration. The GRU and the puzzle input add a little. Adding our 16 hand-crafted features on top gains nothing, so the network already extracts what they encode. Two input groups, edge features and visit counts, slightly hurt. The validation folds agree, so feature selection on validation data would probably drop them; we report the model we fixed before testing. Adnaan will now show how robust these results are.

## 11. Stress tests: the censoring assumption and the coder
*Adnaan, about 1 min 15 s; 158 words, about 68 s spoken*

The feedback asked how much our conclusions depend on treating timeouts as censored. On the left we replace that assumption: timed-out people would have solved D steps after the clock ran out, from one to ten, or never. The absolute C-index moves a lot, from 0.575 to 0.789, so the assumption matters. The ranking moves less. If timeouts never solve, we beat every alternative. If they would have solved a few steps later, gradient boosting ranks better. A finite D says the last steps of a stuck attempt were close to a solution, which penalises a model that has learned that long, unproductive searches are hopeless. On the right, generalisation. Unseen puzzles cost 0.004 C-index and unseen people 0.000. Applied without retraining to graphs written by DeepSeek or Llama-4, the drop is at most 0.003, well within our 0.05 budget, so G3 is met. The human-coded subsets have about 45 attempts each, too few to conclude either way.

## 12. Would it help a tutor? An offline hint simulation
*Adnaan, about 1 min 10 s; 154 words, about 66 s spoken*

Would this help a tutor? We simulate a simple policy offline: one hint, the first time the forecast of solving within three steps drops below a threshold. Top left is the attempt from earlier: a promising first step, then two dead ends, and at step 3 the forecast falls below 0.10, five steps before this person timed out. Over all test attempts, a threshold of 0.10 reaches 68% of the people who will time out, a median of 6 steps before the end, while only 5.8% of the people who go on to solve get a hint they did not need. On the right is the forecast-free rule, hint at a fixed step. At the same five percent of unneeded hints it reaches 48% of timeouts against 60% for our forecast, and it fires later. This is offline: it shows when hints would fire, not whether they help learning; that needs a live study.

## 13. Conclusions
*Adnaan, about 50 s; 99 words, about 42 s spoken*

To conclude. The architecture meets the structural constraints by construction, and G2 and G3 are met. G1 is only partly met: we clearly beat six alternatives but tie a well-tuned gradient boosting model on features we designed for this task. Our take-away: given only raw search graphs, a graph network reaches the level of hand-designed features, gives a calibrated forecast, and transfers to graphs written by other language models. Next we would model the timeout as its own outcome, add the spoken words, and run a live study of forecast-triggered hints. Thank you, we are happy to take questions.

## 14. References
*backup, about -; 4 words, about 2 s spoken*

Backup slide for questions.
