# Project 3 — Risk-Aware Credit Approval Decision Engine

**Authors:** Yogesh Balasubramanian and Rakshith Reddy Bellibatlu Chandrashekarareddy

## Scope and assignment compliance
This project uses the **official Gymnasium Blackjack-v1** environment (version 1.2.3, `natural=False, sab=False`) to represent a sequential decision under uncertainty. The single business domain is credit approval. The conceptual decision-support engine considers increasing proposed credit exposure or stopping the increases and referring the current proposal to underwriting review. Neither action alone approves or rejects a loan. The simulator is not a real credit-scoring or lending system.

| RL concept | Blackjack-v1 | Credit approval analogy |
|---|---|---|
| Agent | Player | Credit decision-support engine |
| Environment | Simulator | Loan application (conceptual) |
| State | Player sum, dealer visible card, usable ace | Cumulative proposed exposure, external repayment uncertainty, flexibility to revise terms |
| Action | Hit 1 / Stick 0 | Consider increasing proposed exposure / Stop further increases |
| Reward | Win +1, loss -1, draw 0 | Affordable repayment / default, affordability failure or exposure breach / no net incremental benefit or harm |
| Episode | One completed game | One credit application cycle |

The analogy does not replace the simulator's states or rewards with borrower features. No real borrower data, loan amount, credit score, approval, default rate or live deployment is claimed.

## Reproduce the official run
Python 3.12 recommended. Use the repository root.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python engine.py --out results
```
For Windows use `.venv\\Scripts\\activate`. The notebook `Project3_Official_Gymnasium.ipynb` provides the same walkthrough with an import of the repository module. No custom Blackjack emulator or offline fallback is used.

Q-learning (100,000 training episodes; seed 42; alpha 0.1, gamma 1; epsilon linearly from 1 to 0.05 over first 90%, then constant). Evaluate frozen greedy Q with no exploration or updates on 20,000 episodes per policy. Random policy is a uniformly random reference; both policies start from the same held-out reset seeds (1,000,042 onward). This is a controlled comparison, not a significance test. Ties favor action 0 (stop). Training uses one seed.

## Verified results — same official run
| Metric | Random | Q-learning |
|---|---:|---:|
| Mean reward | -0.4038 | -0.0623 |
| Win rate | 27.685% | 42.245% |
| Loss rate | 68.065% | 48.475% |
| Draw rate | 4.250% | 9.280% |
| Bust rate | 31.065% | 22.805% |
| Hit rate | 49.951% | 51.890% |

Mean reward improved by +0.3415, win rate by +14.56 percentage points, bust rate decreased by 8.26 points. The average reward remains negative. Hit rate is per decision; the other rates are per episode. The first and last 5,000 training episodes have mean rewards -0.4002 and -0.0724 and win rates 27.68% and 41.72%. The chart trend partly reflects decreasing exploration. Detailed exact metrics and provenance are in `results/metrics.json`.

## Learned behavior
At state (18, 6, 0), Q(Stop)=0.190 and Q(Continue)=-0.620, so stop. At (18, 6, 1), values are -0.191 and 0.227, so continue. The usable ace demonstrates flexibility; neither the state nor the Q-values correspond to a real credit score or default probability. The policy lowers simulated bust risk despite slightly higher overall Hit rate.

## System design
Data/context -> **Environment** -> **Training** -> **Policy** -> **Decision system**. The official simulator generates feedback; training is offline. The policy artifact includes Q-values and visit counts. The unchanged generic code `decision()` demonstrates stop/review on opt-out, cap, invalid and low-support flags and returns a reason. The evaluation uses unguarded greedy Q; the guard is an illustrative, separately tested design, not evaluated performance evidence. A proposed credit service would require independent eligibility, affordability and exposure limits, representative validated lending data and human underwriting review. Record proposed exposure, context, reason, policy version, action, override and delayed outcomes. Review weekly; consider monthly batch retraining after diagnosing drift; evaluate and approve the candidate before release.

## Monitoring and ethics
At least 1,000 completed simulated cycles: mean reward drop >0.05 or win rate drop >5 percentage points -> investigate; bust/exposure breach increase >5 points -> pause and review; policy agreement <90% on a fixed state panel -> investigate. These are illustrative simulator thresholds, not calibrated limits for lending. Proposed credit metrics include mature-cohort repayment/default, affordability breaches, approval and adverse outcome disparities, missing feedback and input drift. Stop proposal increases and consider rollback if risk increases. `monitor()` and `stability()` illustrate operational logic.
- Bias: audit approval and repayment outcomes across subgroups and inspect proxy features; toy data cannot prove fairness.
- Risk appetite: independently limit exposure and enforce affordability. Avoid excessive or unjustifiably conservative lending.
- Reward hacking: a loan-volume-only objective could favor unaffordable lending. Account for delayed defaults and borrower harm. Denied applications lack repayment labels, so do not equate missing outcomes with success.
- Human oversight: qualified underwriters decide final loan approval, and risk owners can veto, pause, approve changes or roll back. Record reasons and provide a review mechanism.

## Layout
- `engine.py` official environment, training, evaluation, monitoring and plots (executable implementation unchanged).
- `tests/test_engine.py` verification suite.
- `Project3_Official_Gymnasium.ipynb` notebook (code cells unchanged).
- `results/` original unmodified training CSV, evaluation CSV, metrics JSON, Q-table, learning curves, policy map and test/run logs.
- `docs/` short technical report, architecture diagram, study/viva guide, timed speaker notes and slide PDF.

The business reward mapping and deployment architecture are proposed. This single simulation run does not establish optimality, profitability, fairness or credit performance. The ZIP is GitHub-ready: extract, create a repository, upload these contents (do not upload .venv), and submit the repository URL plus the presentation.

Source: lecturer's Project 3 — Risk-Aware Decision Engine (Blackjack), sections 1–10. Official Gymnasium environment documentation: https://gymnasium.farama.org/environments/toy_text/blackjack/

## Final presentation files
The docs folder contains the final 13-slide Deep Teal PowerPoint and a matching PDF, plus the editable slide-by-slide study guide for presentation preparation.
