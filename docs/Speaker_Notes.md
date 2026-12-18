# Credit approval — 10-minute speaker notes

## Slide 1: Risk-Aware Credit Approval Decision Engine
0:25 | Introduce risk-aware credit approval as a decision-support use case. The model decides whether to consider increasing the proposed credit exposure or stop. The real experiment uses official Gymnasium Blackjack-v1, not borrower data.

## Slide 2: Use Case Overview
0:40 | Imagine a borrower requests credit. Hit means consider increasing the proposed amount, while Stick means stop further increases and send the proposal for underwriting. More credit can benefit the borrower, but it can also raise repayment risk. Neither action alone approves or rejects the loan.

## Slide 3: Reinforcement Learning Formulation
0:50 | Map each reinforcement learning concept. The agent chooses actions, the simulator responds, and the state is (player total, dealer card, usable ace). In credit terms these represent proposed exposure, uncertain repayment context and flexibility to revise terms. One game represents a conceptual application cycle. Rewards are simulated feedback; no real credit score was measured.

## Slide 4: System Architecture Diagram
0:50 | Explain the pipeline: generated experience from the official Gymnasium environment, Q-learning training on CPU, the learned Q-table, then a frozen decision policy. Each action produces a new state and reward. The Q-table is updated only during training and tested offline. Proposed lending service would log its decisions and delayed outcomes for review.

## Slide 5: Business Interpretation
0:45 | In Blackjack a win earns +1, a draw 0 and a loss −1. A bust occurs when the total exceeds 21. In our analogy these represent beneficial affordable repayment, neutral outcome and an adverse lending outcome. Hit considers increasing credit, Stick stops increasing it. The business outcomes are illustrative and not measured in the experiment.

## Slide 6: Technical Approach – Tabular Q-learning
1:00 | The Q-table begins with zero values and updates the selected action after experience. Alpha is 0.1; gamma is 1.0. The Q-learning update combines reward, best next-state value and the previous estimate. At (18,6,0), Stop 0.190 beats Continue −0.620; with a usable ace (18,6,1), Continue 0.227 beats Stop −0.191. Values are actual simulated Q-values, not approval probabilities.

## Slide 7: Exploration and Exploitation
0:40 | Exploration is trying a random action. Exploitation chooses the larger Q-value. Epsilon is the probability of the random branch, even if it happens to choose the greedy action. It begins at 1, decreases linearly to 0.05 after 90,000 episodes, stays there, and is zero for frozen evaluation. No random real-credit experiments are proposed.

## Slide 8: Learning Curve Plots
0:45 | These are original moving-average charts from our run. The first 5,000 episodes reward −0.4002 and win rate 27.68%; the last 5,000 −0.0724 and 41.72%. Learning and decreasing epsilon both contribute to the training trends. These are in-training figures; separate held-out evaluation follows.

## Slide 9: Evaluation Results
0:55 | Our random baseline and Q-learning each use 20,000 evaluation episodes. Reward improves by 0.3415; win rate rises 14.56 percentage points and bust decreases 8.26 points. The learned policy hits slightly more, yet busts less, suggesting selective risk-taking. Mean reward remains negative. Hit rate uses actions; other rates use episodes. These are game metrics, not lending outcomes.

## Slide 10: Learned Policy Visualization
0:55 | This learned policy map comes from the saved Q and visit arrays. Rows are player totals 12–21; columns are dealer visible cards A–10. Left means no usable ace, right means usable ace. H is Continue; S is Stop; dash means at least one action has fewer than 10 visits. At total 18 and dealer 6, without a usable ace choose Stop; with one choose Continue. The credit analogy is exposure, uncertainty and flexibility, not actual credit risk measurements.

## Slide 11: Deployment, Monitoring and Maintenance
0:55 | Explain monitoring as a plan: reward drop above 0.05, win-rate drop over 5 points, bust increase over 5 points or policy agreement below 90% are illustrative alerts. Stop proposed increases and investigate if risk rises. Review weekly; consider monthly retraining only after offline validation. For real lending, separately monitor mature repayment cohorts, affordability and fairness. Human underwriting remains independent.

## Slide 12: Ethical Considerations and Risk Analysis
0:45 | Bias can cause unfair treatment. Risk appetite must be bounded by independent affordability and exposure controls. Reward hacking occurs if increased loan volume hides borrower harm. Human oversight must allow reviewers to stop or roll back unsafe recommendations. No random exploration is proposed on actual lending applicants.

## Slide 13: Conclusion
0:35 | Conclude that Q-learning improved simulated rewards and win rate while reducing busts versus random. We have a working learning implementation and conceptual credit decision-support architecture. Actual real-world lending performance and fairness require borrower data and further validation. Thank the audience.

