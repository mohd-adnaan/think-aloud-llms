# ECSE 552 Group 6: speaker script
Spoken time at 140 words a minute: Adnaan 4.8 min, Cher 3.9 min, Manuel 3.8 min; total 12.5 min of the 15.


## 1. Will They Solve It?
*Adnaan, about 20 s; 46 words, about 20 s spoken*

Hi everyone, we are Group 6: Adnaan, Cher and Manuel. Our project asks a question every tutor faces while someone works on a problem: will this person get there on their own, and how soon? We answer it from the way people search, step by step.

## 2. Introduction & Motivation
*Adnaan, about 1 min 10 s; 153 words, about 66 s spoken*

A tutor must choose when to step in. Research on cognitive tutors calls this the assistance dilemma: a hint that comes too early cuts the learning short, and one that comes too late leaves the learner stuck, a pattern called wheel-spinning that predicts disengagement. The moment we want is the one in the middle, when progress stalls. Our test problem is the Game of 24: four numbers, here 6, 6, 7 and 10, combined with plus, minus, times and divide to make 24. In a recent study by Wurgaft and colleagues, people solved these puzzles while thinking aloud, and each attempt was turned into a search graph. Those graphs exist, but as far as we know nobody has used them to forecast the outcome while the attempt is still going. Knowledge tracing predicts the next exercise, not progress within one attempt, and trap-state analyses find where people got stuck only after the fact.

## 3. Problem Definition
*Adnaan, about 1 min 10 s; 179 words, about 77 s spoken*

Our goal: after each step, predict whether and how soon the person solves it. On the left is one real attempt on 6 6 7 10. Each node is a state, the numbers left; each edge is an operation they tried. After step 1 they reached 3, 6, 6, which can still make 24; then they tried 6 divided by 6 and 6 minus 6, dead ends shown in red. On the right is what our model outputs after each step: the probability of solving at each of the next ten steps, or later. That is a survival model, and the hazard at step k is the chance of solving then, given not solved yet. The number a tutor reads is the probability of solving within three steps, the median length of a solved attempt. For this person it is 0.55 after step 1 and falls to 0.09 after the two dead ends. When someone times out, the label is censored: we only know they did not solve in the steps we saw. Cher will take it from here.

## 4. Problem Definition: Constraints
*Cher, about 1 min; 125 words, about 54 s spoken*

Our design has five constraints, from the proposal. First, causal input with no leakage: the model may only see the graph built from steps 1 to t. The coded graphs contain the answer, so every sequence stops before the solving step, we never use the reached-goal flag, and a test checks that no operation reaches 24. Second, censored outcomes: 46.5 percent of attempts time out; dropping them would bias the model, so we treat them as censored. Third, the graphs are unordered and vary in size, so the model must be permutation-invariant. Fourth, calibration, because a tutor acts on a threshold. Fifth, generalisation to unseen puzzles, people and coders. We turned these into three measurable goals, G1 to G3, which we check in the results.

## 5. Methodology: Resources & Dataset
*Cher, about 1 min 10 s; 138 words, about 59 s spoken*

Our data come from the original paper. 640 people each solved 10 puzzles out loud, 6,400 trials. Only trials whose transcripts contained task-relevant reasoning were coded, 5,143. We replicated the authors' exclusions: we drop the repeated practice puzzle and the 99 people with at most half of their trials relevant, which leaves 4,947 attempts from 541 people on 199 puzzles. The dataset has no stored graphs, only the code that builds them: Claude 3.5 Sonnet translated each transcript into GraphBuilder calls like the ones on the right. We run that code under a whitelist and copy the graph after every operation, which gives 27,136 step snapshots. The same attempts were also coded by DeepSeek-V3, Llama-4 and two humans, which we use to test robustness. Everything runs on a CPU; only the language-model baseline needs a GPU, on Narval.

## 6. Methodology: Dataset Analysis
*Cher, about 1 min; 130 words, about 56 s spoken*

Before modelling, we checked the data. Top: the distribution of puzzle completion rates, to verify the puzzles were not all too easy or too difficult. They span the whole range, from puzzles almost nobody solves to puzzles almost everybody solves, with a mild bimodal shape: some puzzles were considerably difficult. So puzzle difficulty alone carries a lot of signal, and it is our simplest baseline. Bottom: what implicit information might the data contain? About a third of successful attempts reach a state one operation away from 24, but only around 5 percent of unsuccessful ones do, and unsuccessful people who reach one often leave it without taking the winning move. Whether someone continues pursuing a winning path is exactly the kind of pattern a network can learn from the graph.

## 7. Methodology: Solution
*Cher, about 1 min 10 s; 150 words, about 64 s spoken*

Here is the pipeline every model shares. Each attempt becomes a sequence of snapshots, and each snapshot gets node, edge, step and puzzle features: for nodes, the visit count, depth, how many numbers are left, and from an exact solver whether 24 is still reachable. The splits are frozen once and shared by every model: five folds grouped by puzzle, so test puzzles are never seen in training, and separately five folds grouped by person. In each round one fold is the test set, the next one is validation for tuning and early stopping, and the other three are for training. We compare against seven alternatives on exactly these folds: puzzle difficulty only, a trap-state lookup, logistic regression, Cox regression and gradient boosting on 16 hand-crafted graph features, and a sequence-only GRU. A language-model reader that is not the graph coder runs on Narval. Manuel will now present our model.

## 8. Methodology: Architecture
*Manuel, about 1 min 20 s; 168 words, about 72 s spoken*

Our model, GraphSurv, has three learned parts, each tied to a constraint. After every step, three GINE layers, a graph isomorphism network that also reads edge features, embed the graph; sum aggregation makes it permutation-invariant and handles any size. We pool with the sum, the mean and the state the person is in now. A GRU runs across steps, so it captures the order of the search and only ever sees the past. The hazard head outputs ten hazards, and the censored likelihood is how timeouts are used: a solved attempt contributes the probability of solving exactly when it did, a timed-out one only the probability of not solving in the steps we saw. The orange numbers come from retraining without each part: the graph encoder is worth 0.105 C-index, the solver features 0.095, learning from timeouts 0.060, and the GRU 0.008. The model has about 80 thousand parameters, eight settings were tuned on validation folds only, and a fit takes about 34 seconds on one CPU core.

## 9. Results: Metrics
*Manuel, about 50 s; 119 words, about 51 s spoken*

Every model is scored the same way, pooled over the five test folds. The C-index asks whether the model ranks who solves sooner, and it uses the censored attempts; it is our main metric for G1. AUROC measures the tutor's actual decision: will they solve within three steps. Expected calibration error checks that a predicted 30 percent means 30 percent, goal G2, and the Brier score measures the overall accuracy of the probabilities. Steps from the same person are not independent, so, as the feedback asked, every interval comes from resampling whole participants a thousand times, and model differences are paired on the same resamples. We also report the spread over three seeds and the metrics by step position.

## 10. Results: Baseline vs Our Model
*Manuel, about 1 min 10 s; 126 words, about 54 s spoken*

Here are the results on unseen puzzles, filled markers, and unseen people, open markers, with 95 percent intervals. Our model reaches a C-index of 0.803 and an AUROC of 0.831. Against six of the seven alternatives the gain is clear, between 0.027 and 0.125, and every paired interval excludes zero. In AUROC, puzzle difficulty alone gives about 0.694, the hand-crafted graph features about 0.803, adding the puzzle about 0.828, and the GRU ties the hand-crafted features. The exception is gradient boosting on the hand-crafted features plus puzzle difficulty: against it we tie, the difference is +0.001 with an interval from −0.003 to 0.005. Our probabilities are slightly better: the Brier score is 0.132 against 0.136, and that difference is significant. So G1 is only partly met.

## 11. Results: Analysis – early, calibrated, general
*Manuel, about 1 min; 120 words, about 51 s spoken*

Three more checks. On the left, performance by step position, which the feedback asked for: after only one step the model reaches 0.774, against 0.681 for puzzle difficulty and 0.724 for the GRU without graphs, and it stays level with gradient boosting at every position. On the right, calibration: predicted and observed rates match across the range, with an expected calibration error of 0.009, so G2 is met. At the bottom, generalisation: unseen puzzles cost 0.004 C-index and unseen people nothing. Applied without retraining to graphs written by DeepSeek or Llama-4, the drop is at most 0.003, well within the 0.05 budget, so G3 is met. The human-coded sets are too small to decide. Adnaan will cover censoring and tutoring.

## 12. Results: Analysis – censoring and tutoring
*Adnaan, about 1 min 15 s; 160 words, about 69 s spoken*

The feedback asked how much our conclusions depend on treating timeouts as censored. On the left we replace that assumption: timed-out people would have solved D steps after the clock ran out, or never. The C-index moves a lot, so the assumption matters, but the ranking is more stable: if timeouts never solve, we beat every alternative, by +0.013 over boosting; if they would have solved a few steps later, boosting ranks better, because a finite D says a stuck attempt was close to a solution. On the right is an offline tutoring simulation: one hint the first time the forecast of solving within three steps drops below a threshold. At 0.10 it reaches 68% of people who will time out, a median of 6 steps before the end, and only 5.8% of people who go on to solve get a hint they did not need. A fixed 'hint at step k' rule at a similar false-alarm rate reaches 53%.

## 13. Conclusion
*Adnaan, about 50 s; 122 words, about 52 s spoken*

To conclude. The design meets its structural constraints by construction, and the calibration and generalisation goals are met. Beating every baseline is only partly met, because we tie a well-tuned gradient boosting model on features we designed for this task. On the plus side, one model gives a calibrated forecast after every step, uses all attempts including timeouts, and learns its own graph features. On the minus side, it only ties boosting, it counts steps rather than seconds, its ranking depends on the censoring assumption, and the tutoring result is offline. Next we would model the timeout as its own outcome, add the spoken words, stack the two models, since a simple rank average already reaches 0.807, and test forecast-triggered hints live.

## 14. References
*Adnaan, about 10 s; 8 words, about 3 s spoken*

Thank you, we are happy to take questions.
