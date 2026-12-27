# HW04 — Policy Gradient Methods on Swimmer-v5

## 1. Objective

This experiment compares Vanilla REINFORCE with REINFORCE with a learned state-value baseline (Monte Carlo actor-critic). The objective is to examine how the baseline affects learning progress, final policy performance, variability across random seeds, and training time under an identical environment-step budget.

## 2. Environment and methods

The experiments use Gymnasium's `Swimmer-v5` environment with MuJoCo. The agent receives an eight-dimensional observation and controls two continuous joint torques bounded to [-1, 1]. The default reward is forward velocity minus a small control cost:

$$r_t=v_{x,t}-10^{-4}\lVert a_t\rVert_2^2.$$

Each step represents 0.04 simulated seconds. Both termination and time-limit truncation end the finite-horizon rollout; the last reward is included and no value is bootstrapped beyond the end. The training logs confirm that every recorded training episode lasted 1,000 environment steps.

Both methods use a stochastic policy with a diagonal Gaussian distribution followed by a tanh transformation. The joint action log-probability includes the change-of-variables correction for this transformation. The policy network has two hidden layers of 32 units each with tanh activations, and outputs two action means. The log standard deviations are two learned, state-independent parameters (not extra network outputs); they are clamped before exponentiation. For a sampled latent action $u_i$, the executed action is $a_i=\tanh(u_i)$, and the corrected joint log density is

$$\log\pi_\theta(a\mid s)=\sum_{i=1}^{2}\left[\log\mathcal{N}(u_i;\mu_i(s),\sigma_i^2)-\log(1-\tanh^2(u_i))\right].$$

The code evaluates the Jacobian correction using a numerically stable softplus expression. Samples are generated using `Normal.sample()` and are converted to NumPy for the simulator; the log-probability retains its computational graph for the score-function gradient. Both methods use the same sampling implementation, so bounding the actions does not introduce a difference between their policies.

For Vanilla REINFORCE, the Monte Carlo reward-to-go is

$$G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k.$$

The policy loss for a batch of $B$ episodes is

$$L_{\pi}=-\frac{1}{B}\sum_{i=1}^{B}\sum_{t=0}^{T_i-1}\gamma^t G_{i,t}\log\pi_\theta(a_{i,t}\mid s_{i,t}).$$

REINFORCE with Baseline uses a separate value network to estimate the expected return from each state. Its advantage estimate is

$$\hat A_t=G_t-V_\phi(s_t).$$

The actor uses the same policy loss, replacing $G_t$ with $\hat A_t$. The value network is trained using the mean squared error between its predictions and Monte Carlo returns:

$$L_V(\phi)=\frac{1}{\sum_i T_i}\sum_{i=1}^{B}\sum_{t=0}^{T_i-1}(V_\phi(s_{i,t})-G_{i,t})^2.$$

The implementation averages per-episode MSEs; because all recorded episodes have the same length, this equals the transition-weighted MSE. Advantages are computed using the value network before fitting it to the current batch, and gradients from the actor loss do not propagate into the critic. The critic receives 20 optimization updates per batch, recomputing the loss after each parameter change on the same collected states and returns. Policy updates occur only once per fresh batch of ten full episodes. This is a Monte Carlo baseline method rather than a TD-based actor-critic algorithm: no bootstrapping is used.

## 3. Experimental setup

| Parameter | Setting |
|---|---|
| Training seeds | 0, 1, 2 per method |
| Environment steps per run | 500,000 |
| Episode length | 1,000 steps |
| Episodes per policy update | 10 |
| Policy updates per run | 50 |
| Discount factor | 1.0 |
| Policy architecture | 8 → 32 → 32 → 2 |
| Value architecture | 8 → 32 → 32 → 1 |
| Optimizer | Adam |
| Policy learning rate | 0.003 |
| Value learning rate | 0.01 |
| Critic updates per batch | 20 (baseline only) |
| Gradient norm clipping | 10 (both networks) |
| Hidden-layer weight initialization | PyTorch Linear default (both networks) |
| Bias and output initialization | Zero biases; output-layer weights multiplied by 0.01 (both networks) |
| Initial log standard deviation | -0.5 |
| Log standard deviation bounds | [-5, 1] |
| Evaluation episodes per phase | 10 |
| Evaluation reset seeds | 30000–30009 |
| Device / PyTorch threads | CPU / 1 |

The six runs use a total of 3,000,000 training environment steps (3,000 training episodes and 300 policy updates). Each baseline run additionally performs 1,000 critic updates. Each policy is evaluated before training and after the final update using stochastic actions in a separate evaluation environment, without learning. Evaluation is excluded from the training-step budget and uses the final checkpoint, not a checkpoint selected for high evaluation return.

**Randomness and fairness.** For each training seed, the code seeds Python, NumPy, PyTorch, and the action and observation spaces. Training episode $j$ uses reset seed `seed + j` with $j=0,\ldots,499$. The policy is initialized first in both methods; critic initialization uses `torch.random.fork_rng(devices=[])` so it does not advance the CPU policy-sampling stream. Evaluation uses a separate CPU RNG context, seeded with 30000, and environment reset seeds 30000–30009, identically before and after training. As a cross-check, all ten initial evaluation returns and all ten first-batch training returns agree exactly between the two methods for each paired training seed. Later trajectories can differ once the policies diverge. Adjacent training seeds have overlapping reset-seed sequences; they are distinct training runs, not disjoint sets of sampled reset seeds.

No reward shaping, return/advantage normalization, entropy bonus, replay, or early stopping is used in the reviewed code. The 500,000-step results are the required comparison; shorter development runs are excluded.

### 3.1 Execution environment

All six recorded `metadata.json` files agree on the following configuration. The experiments were run in a Linux virtual machine, as described in the development session.

| Component | Recorded value |
|---|---|
| Platform | `Linux-7.0.0-44-generic-aarch64-with-glibc2.39` |
| Architecture | `aarch64` (ARM64) |
| Processor field | `aarch64` |
| Training device | CPU |
| PyTorch intra-op threads | 1 |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cpu |
| NumPy | 2.2.6 |
| Gymnasium | 1.2.3 |
| MuJoCo | 3.15.0 |

The exact physical or virtual CPU model, Linux distribution release and Matplotlib version were not recorded in the six metadata files. They are not inferred from the architecture or from package installation instructions. Training time was measured around the training function, including the final parameter update. Evaluation wall time was not separately recorded, so the combined training-and-evaluation time cannot be recovered exactly from these files.

## 4. Results

The results below were independently recalculated from the raw logs committed to the `hw04` branch at commit [`c83310ad7aa5b5be61a70487ebb604374ab3c587`](https://github.com/GilPasi/RAS-Course/tree/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution). The source files are the six sets of `training_logs.csv`, `evaluation_logs.csv`, and `metadata.json` under [`student_solution/build/hw04/`](https://github.com/GilPasi/RAS-Course/tree/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution/build/hw04).

All 3,000 training records contain the expected episode number, seed, method, length and cumulative step count, with finite returns and nondecreasing elapsed times. All 120 evaluation records contain finite returns and the specified reset seeds (ten initial and ten final episodes per run). All six runs reach exactly 500,000 training steps. The summary tables and figures were regenerated from these records, independently of the previously submitted summary numbers. This verifies the recorded data and their aggregation; it is not a rerun of the simulation.

### 4.1 Training curves

![Training comparison for both methods](training_comparison.png)

*Figure 1. Regenerated from the raw training logs. Mean training return across three seeds, using a trailing moving average of 10 episodes per seed. Shading represents one sample standard deviation across the three smoothed seed curves at matching cumulative environment steps; it is not a confidence interval.*

Both methods improve during training and initially follow similar trajectories. A clearer separation emerges around 150,000–200,000 steps. At 100,000, 200,000, 300,000 and 500,000 steps, the trailing ten-episode mean returns (averaged across the three seeds) are:

| Training steps | Vanilla REINFORCE | REINFORCE with Baseline |
|---:|---:|---:|
| 100,000 | 30.42 | 30.31 |
| 200,000 | 49.52 | 60.19 |
| 300,000 | 56.57 | 95.00 |
| 500,000 | 72.19 | 126.15 |

By the final training batch the baseline has a mean return of 126.15 versus 72.19 for vanilla. These are training returns under changing exploratory policies, not the separate final evaluation results.

The baseline method exhibits a wider spread across seeds at some later points: at 400,000 steps, the sample SD of the smoothed returns is 49.91 for the baseline and 18.56 for vanilla; at 500,000 steps the corresponding values are 18.39 and 12.83. Therefore, the training curves support improved average performance, but do not establish reduced variability of training returns.

### 4.2 Policy evaluation

![Policy evaluation before and after training](evaluation_comparison.png)

*Figure 2. Regenerated from the raw evaluation logs. Mean evaluation return before and after training. Error bars represent one sample standard deviation across the three seed-level evaluation means, not a confidence interval.*

| Method | Initial return (mean ± SD) | Final return (mean ± SD) | Mean improvement |
|---|---:|---:|---:|
| Vanilla REINFORCE | -2.72 ± 1.24 | 73.30 ± 9.67 | 76.02 |
| REINFORCE with Baseline | -2.72 ± 1.24 | 122.84 ± 9.69 | 125.56 |

The identical initial evaluation results are consistent with the paired initialization and evaluation protocol. Both methods learn substantially better policies. The baseline method achieves a final mean return 49.54 points higher than Vanilla REINFORCE, corresponding to approximately 67.6% higher final return.

### 4.3 Per-seed results

Each initial and final entry below is the mean ± sample standard deviation over ten evaluation episodes for that seed. These within-seed standard deviations differ from the across-seed standard deviations in the preceding table.

| Method | Seed | Initial return | Final return | Improvement | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Vanilla REINFORCE | 0 | -2.70 ± 9.29 | 72.22 ± 5.24 | 74.93 | 454.24 |
| Vanilla REINFORCE | 1 | -1.49 ± 10.27 | 83.47 ± 17.81 | 84.96 | 429.42 |
| Vanilla REINFORCE | 2 | -3.96 ± 8.71 | 64.22 ± 18.52 | 68.18 | 406.65 |
| REINFORCE with Baseline | 0 | -2.70 ± 9.29 | 112.14 ± 12.23 | 114.84 | 429.78 |
| REINFORCE with Baseline | 1 | -1.49 ± 10.27 | 131.01 ± 17.22 | 132.50 | 456.68 |
| REINFORCE with Baseline | 2 | -3.96 ± 8.71 | 125.36 ± 10.36 | 129.33 | 425.37 |

The baseline outperforms Vanilla REINFORCE for every paired seed. The final return differences are 39.92, 47.54, and 61.14 for seeds 0, 1, and 2, respectively. Even the lowest baseline seed mean exceeds the highest vanilla seed mean.

### 4.4 Computational cost

| Method | Mean training time ± SD (s) |
|---|---:|
| Vanilla REINFORCE | 430.10 ± 23.80 |
| REINFORCE with Baseline | 437.28 ± 16.95 |

The baseline method takes approximately 7.18 additional seconds per run on average (1.7%). The combined measured training time is approximately 43.37 minutes, excluding evaluation and output generation. Although the baseline requires additional critic updates, the observed wall-clock overhead is small in this experimental configuration. With only three runs per method, the timing difference should not be interpreted as a precise estimate of computational overhead.

## 5. Discussion and limitations

A state-dependent baseline can reduce the variance of the policy-gradient estimator without changing its expected value, provided it is independent of the sampled action conditional on the state. Subtracting the estimated value allows the actor to distinguish actions followed by better-than-expected returns from those followed by worse-than-expected returns. This provides a plausible explanation for the faster improvement and higher final returns observed here.

However, the experiment does not directly measure gradient variance. The wider training bands for the baseline and the nearly identical final across-seed standard deviations (9.67 and 9.69) illustrate why gradient-estimator variance should not be confused with variability of observed returns across independently trained policies.

Only three training seeds and ten evaluation episodes per seed are available. Consequently, the results provide descriptive evidence rather than a formal demonstration of statistical significance or generalization to other environments. The fixed hyperparameters and single environment also limit the scope of the comparison. All six required run logs are complete and all six final evaluation means improve over their respective initial means. The repository records do not establish whether any other attempts failed or were interrupted; earlier development runs are excluded from the reported comparison. Because the value network receives observations without a remaining-horizon feature, it approximates a state-dependent baseline across the finite episode rather than a separately time-indexed value function. The finite-horizon return is still computed correctly. No direct measurements of gradient variance, evaluation time, or setup-check outcomes are available in the committed experiment logs.

## 6. Conclusion

Both policy-gradient methods successfully learn to improve their performance on Swimmer-v5. Under the same 500,000-step training budget, REINFORCE with a learned baseline achieves a substantially higher mean final evaluation return (122.84 versus 73.30), outperforms Vanilla REINFORCE for all three paired seeds, and incurs only a small observed increase in training time. These findings support the practical benefit of a learned state-value baseline in this experimental setting.

## 7. Reproduction

From the repository root, with the assignment environment activated:

```bash
python assignments/hw04/my_solution/student_solution/run_experiments.py
python assignments/hw04/my_solution/student_solution/compare_results.py
```

To demonstrate a final policy without further learning:

```bash
python assignments/hw04/my_solution/student_solution/policy_demo.py --method reinforce --seed 0 --max-steps 500000
python assignments/hw04/my_solution/student_solution/policy_demo.py --method actor_critic --seed 0 --max-steps 500000
```

The experiment scripts generate per-episode training logs, evaluation logs, metadata, final policy checkpoints, and comparison figures. The reviewed scripts currently store their run outputs under `student_solution/build/hw04/<method>/seed_<seed>/steps_500000/`; the six final policy checkpoint paths exist at the cited repository revision. The comparison script copies raw logs and metadata into `student_solution/results/raw/` and generates summary CSVs and plots in `student_solution/results/`. The report package contains comparison plots regenerated from the committed logs and independent summary CSVs. Both live-demo commands above select seed 0 as a fixed demonstration choice, rather than selecting the highest-scoring seed.

Setup checks can be reproduced from the repository root:

```bash
python assignments/hw04/my_solution/demo_env.py
python -m pytest -q assignments/hw04/tests
```

The exact output of these setup checks was not included in the committed experiment data; it should be added to the submission README after running the checks. The assignment also requests the CPU model and total training/evaluation wall time. The recorded architecture and training times are reported above; the CPU model and historical evaluation runtime remain unrecorded. To obtain the VM-visible CPU model, run `lscpu` in the training VM; a separately measured evaluation time should be explicitly labeled as a new measurement.

### References and evidence

- [HW04 assignment instructions](https://github.com/GilPasi/RAS-Course/blob/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/instructions.md).
- [Network definitions and optimizers](https://github.com/GilPasi/RAS-Course/blob/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution/networks.py).
- [Training algorithms](https://github.com/GilPasi/RAS-Course/blob/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution/reinforce.py).
- [Evaluation and run metadata](https://github.com/GilPasi/RAS-Course/blob/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution/main.py).
- [Result aggregation and smoothing](https://github.com/GilPasi/RAS-Course/blob/c83310ad7aa5b5be61a70487ebb604374ab3c587/assignments/hw04/my_solution/student_solution/compare_results.py).
- Course Week 9 lecture, *Policy gradients to actor–critic: essentials*, as referenced in the assignment instructions.
