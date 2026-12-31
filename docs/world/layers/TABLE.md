# All results of the ceiling study

Made by `table.py` from `results.jsonl`: 87 arms, 24 paired seeds (14000-14023), two runs per seed averaged. 0 = random, 1 = oracle, 95% t intervals.
What the arms are: `arms_layers.py` and `PLAN.md`. An arm called `C2_pit` is the stack C2 with the pit layer taken out; `O_pit` is the ordinary stack with the pit layer made perfect.
"Better in" counts the valleys where the difference is above 0.

**A. One perfect layer added to the watcher**

| Arm | Seeds | Score | Gain over watch | Better in |
|---|---|---|---|---|
| watch | 24 | +0.600 [+0.564, +0.635] | | |
| recall | 24 | 0.651 | +0.051 [+0.027, +0.076] | 21/24 |
| transfer | 24 | 0.779 | +0.179 [+0.154, +0.205] | 24/24 |
| kernel | 24 | 0.601 | +0.001 [-0.023, +0.026] | 13/24 |
| who | 24 | 0.645 | +0.045 [+0.027, +0.063] | 20/24 |
| sight | 24 | 0.643 | +0.043 [+0.023, +0.064] | 21/24 |
| trial | 24 | 0.752 | +0.153 [+0.129, +0.177] | 24/24 |
| trial50 | 24 | 0.693 | +0.093 [+0.070, +0.117] | 23/24 |
| trial25 | 24 | 0.674 | +0.074 [+0.055, +0.093] | 24/24 |
| when | 24 | 0.705 | +0.105 [+0.058, +0.152] | 21/24 |
| trial_when | 24 | 0.807 | +0.207 [+0.178, +0.237] | 24/24 |
| legacy | 24 | 0.555 | -0.045 [-0.089, -0.001] | 4/24 |
| legacy_cap | 24 | 0.651 | +0.052 [+0.018, +0.086] | 17/24 |
| princ | 24 | 0.798 | +0.198 [+0.162, +0.234] | 24/24 |
| princ_search | 24 | 0.804 | +0.205 [+0.159, +0.250] | 24/24 |

**B. Best stack of perfect layers without principles; one removed**

| Arm | Seeds | Score | Lost against R2_all | Better in |
|---|---|---|---|---|
| R2_all | 24 | +0.871 [+0.836, +0.906] | | |
| watch | 24 | 0.600 | +0.272 [+0.231, +0.313] | 24/24 |
| R2_transfer | 24 | 0.868 | +0.003 [-0.038, +0.045] | 17/24 |
| R2_sight | 24 | 0.923 | -0.051 [-0.083, -0.020] | 4/24 |
| R_trial | 24 | 0.796 | +0.075 [+0.035, +0.115] | 20/24 |
| R2_legacy | 24 | 0.900 | -0.029 [-0.059, +0.002] | 11/24 |
| R2_watching | 24 | 0.923 | -0.051 [-0.076, -0.026] | 2/24 |

**B, the same stack but nobody watches; one removed**

| Arm | Seeds | Score | Lost against R2_watching | Better in |
|---|---|---|---|---|
| R2_watching | 24 | +0.923 [+0.896, +0.949] | | |
| R3_transfer | 24 | 0.886 | +0.036 [+0.004, +0.069] | 19/24 |
| R3_trial | 24 | 0.815 | +0.107 [+0.082, +0.132] | 23/24 |
| R3_legacy | 24 | 0.729 | +0.194 [+0.135, +0.253] | 24/24 |

**B without any perfect trials; one removed**

| Arm | Seeds | Score | Lost against R_trial | Better in |
|---|---|---|---|---|
| R_trial | 24 | +0.796 [+0.781, +0.811] | | |
| Q_transfer | 24 | 0.636 | +0.160 [+0.132, +0.188] | 24/24 |
| Q_sight | 24 | 0.794 | +0.002 [-0.004, +0.008] | 14/24 |
| Q_legacy | 24 | 0.779 | +0.017 [+0.001, +0.033] | 15/24 |

**B as first planned; one removed**

| Arm | Seeds | Score | Lost against R_all | Better in |
|---|---|---|---|---|
| R_all | 24 | +0.852 [+0.841, +0.863] | | |
| R_transfer | 24 | 0.716 | +0.136 [+0.107, +0.166] | 24/24 |
| R_sight | 24 | 0.851 | +0.002 [-0.004, +0.007] | 14/24 |
| R_trial | 24 | 0.796 | +0.056 [+0.046, +0.067] | 24/24 |
| R_legacy | 24 | 0.868 | -0.015 [-0.024, -0.006] | 7/24 |

**C. Best stack of perfect layers around fitted principles; one removed**

| Arm | Seeds | Score | Lost against C2_all | Better in |
|---|---|---|---|---|
| C2_all | 24 | +0.931 [+0.910, +0.951] | | |
| R2_all | 24 | 0.871 | +0.059 [+0.022, +0.097] | 19/24 |
| C2_passing | 24 | 0.867 | +0.064 [+0.028, +0.099] | 20/24 |
| C2_pit | 24 | 0.929 | +0.002 [-0.013, +0.016] | 13/24 |
| C2_search | 24 | 0.916 | +0.015 [-0.014, +0.044] | 13/24 |
| C2_judge | 24 | 0.927 | +0.004 [-0.006, +0.015] | 8/24 |
| C2_transfer | 24 | 0.868 | +0.062 [+0.034, +0.091] | 22/24 |
| C2_sight | 24 | 0.944 | -0.013 [-0.028, +0.002] | 7/24 |
| C2_legacy | 24 | 0.928 | +0.002 [-0.008, +0.012] | 13/24 |
| C_trial | 24 | 0.822 | +0.109 [+0.056, +0.161] | 24/24 |
| C2_watching | 24 | 0.946 | -0.015 [-0.023, -0.008] | 4/24 |

**C as first planned; one removed**

| Arm | Seeds | Score | Lost against C_all | Better in |
|---|---|---|---|---|
| C_all | 24 | +0.858 [+0.848, +0.868] | | |
| R_all | 24 | 0.852 | +0.006 [-0.001, +0.012] | 13/24 |
| C_passing | 24 | 0.857 | +0.001 [-0.004, +0.005] | 15/24 |
| C_pit | 24 | 0.857 | +0.001 [-0.007, +0.008] | 12/24 |
| C_search | 24 | 0.857 | +0.001 [-0.003, +0.006] | 10/24 |
| C_judge | 24 | 0.855 | +0.003 [-0.003, +0.008] | 9/24 |
| C_transfer | 24 | 0.725 | +0.133 [+0.087, +0.179] | 24/24 |
| C_sight | 24 | 0.857 | +0.001 [-0.001, +0.004] | 13/24 |
| C_legacy | 24 | 0.878 | -0.020 [-0.028, -0.012] | 3/24 |
| C_trial | 24 | 0.822 | +0.036 [-0.029, +0.101] | 11/24 |

**D. Ordinary stack; one layer made perfect**

| Arm | Seeds | Score | Gain over O | Better in |
|---|---|---|---|---|
| O | 24 | +0.790 [+0.752, +0.827] | | |
| O_principles | 24 | 0.881 | +0.091 [+0.038, +0.145] | 20/24 |
| O_free | 24 | 0.777 | -0.013 [-0.042, +0.016] | 8/24 |
| O_pit | 24 | 0.835 | +0.045 [+0.024, +0.066] | 19/24 |
| O_search | 24 | 0.790 | +0.001 [-0.008, +0.009] | 13/24 |
| O_judge | 24 | 0.818 | +0.028 [+0.016, +0.040] | 21/24 |
| O_recall | 24 | 0.813 | +0.023 [+0.008, +0.038] | 17/24 |
| O_transfer | 24 | 0.872 | +0.082 [+0.057, +0.106] | 23/24 |
| O_sight | 24 | 0.795 | +0.005 [-0.006, +0.015] | 13/24 |
| O_legacy | 24 | 0.698 | -0.092 [-0.115, -0.068] | 0/24 |
| O_legacy_cap | 24 | 0.803 | +0.013 [-0.010, +0.035] | 16/24 |
| O_legacy_pits | 24 | 0.812 | +0.022 [+0.009, +0.035] | 22/24 |
| O_trial | 24 | 0.763 | -0.027 [-0.046, -0.008] | 5/24 |
| O_trial_when | 24 | 0.825 | +0.035 [+0.020, +0.050] | 22/24 |

**E. Ordinary stack; one layer replaced by its simple rival**

| Arm | Seeds | Score | Lost against O | Better in |
|---|---|---|---|---|
| O | 24 | +0.790 [+0.752, +0.827] | | |
| watch | 24 | 0.600 | +0.190 [+0.144, +0.237] | 23/24 |
| E_passing | 24 | 0.534 | +0.255 [+0.156, +0.355] | 22/24 |
| E_pit | 24 | 0.713 | +0.077 [+0.053, +0.100] | 23/24 |
| E_search | 24 | 0.806 | -0.016 [-0.042, +0.011] | 10/24 |
| E_watching | 24 | 0.740 | +0.049 [+0.028, +0.071] | 20/24 |
| E_memory | 24 | 0.741 | +0.049 [+0.012, +0.087] | 17/24 |
| E_trials | 24 | 0.764 | +0.026 [+0.018, +0.035] | 21/24 |

**F1. Ordinary stack with true principles; one replaced**

| Arm | Seeds | Score | Lost against O_principles | Better in |
|---|---|---|---|---|
| O_principles | 24 | +0.881 [+0.854, +0.909] | | |
| watch | 24 | 0.600 | +0.282 [+0.233, +0.330] | 24/24 |
| O | 24 | 0.790 | +0.091 [+0.038, +0.145] | 20/24 |
| T_pit | 24 | 0.810 | +0.072 [+0.052, +0.091] | 23/24 |
| T_search | 24 | 0.845 | +0.036 [+0.021, +0.051] | 20/24 |
| T_watching | 24 | 0.851 | +0.030 [+0.016, +0.044] | 19/24 |
| T_memory | 24 | 0.881 | -0.000 [-0.014, +0.014] | 8/24 |

**F2. Quality of the principles, against the watcher**

| Arm | Seeds | Score | Gain over watch | Better in |
|---|---|---|---|---|
| watch | 24 | +0.600 [+0.564, +0.635] | | |
| O_principles | 24 | 0.881 | +0.282 [+0.233, +0.330] | 24/24 |
| F15 | 24 | 0.827 | +0.227 [+0.183, +0.271] | 24/24 |
| F30 | 24 | 0.678 | +0.079 [-0.007, +0.165] | 20/24 |
| F60 | 24 | 0.325 | -0.275 [-0.397, -0.154] | 6/24 |
| O | 24 | 0.790 | +0.190 [+0.144, +0.237] | 23/24 |
| E_passing | 24 | 0.534 | -0.065 [-0.164, +0.033] | 10/24 |

**F3. Perfect self-doubt, 30% wrong**

| Arm | Seeds | Score | Gain over F30 | Better in |
|---|---|---|---|---|
| F30 | 24 | +0.678 [+0.608, +0.748] | | |
| F30_judge | 24 | 0.772 | +0.094 [+0.027, +0.160] | 22/24 |

**F4. Perfect self-doubt, 60% wrong**

| Arm | Seeds | Score | Gain over F60 | Better in |
|---|---|---|---|---|
| F60 | 24 | +0.325 [+0.211, +0.438] | | |
| F60_judge | 24 | 0.620 | +0.295 [+0.211, +0.379] | 24/24 |

**H. How many pots the principles rest on, against the watcher**

| Arm | Seeds | Score | Gain over watch | Better in |
|---|---|---|---|---|
| watch | 24 | +0.600 [+0.564, +0.635] | | |
| E_passing | 24 | 0.534 | -0.065 [-0.164, +0.033] | 10/24 |
| P_life_judge | 24 | 0.618 | +0.018 [-0.065, +0.101] | 14/24 |
| P500 | 24 | 0.532 | -0.067 [-0.159, +0.024] | 8/24 |
| P1500 | 24 | 0.546 | -0.053 [-0.120, +0.014] | 11/24 |
| P5000 | 24 | 0.691 | +0.091 [+0.015, +0.167] | 20/24 |
| O | 24 | 0.790 | +0.190 [+0.144, +0.237] | 23/24 |

**X. Principles and pit sense together, against the watcher**

| Arm | Seeds | Score | Gain over watch | Better in |
|---|---|---|---|---|
| watch | 24 | +0.600 [+0.564, +0.635] | | |
| X_life_look | 24 | 0.468 | -0.131 [-0.239, -0.024] | 7/24 |
| E_passing | 24 | 0.534 | -0.065 [-0.164, +0.033] | 10/24 |
| X_life_pit | 24 | 0.569 | -0.031 [-0.111, +0.049] | 12/24 |
| E_pit | 24 | 0.713 | +0.114 [+0.060, +0.167] | 20/24 |
| O | 24 | 0.790 | +0.190 [+0.144, +0.237] | 23/24 |
| O_pit | 24 | 0.835 | +0.235 [+0.185, +0.285] | 23/24 |
| T_pit | 24 | 0.810 | +0.210 [+0.164, +0.256] | 24/24 |
| O_principles | 24 | 0.881 | +0.282 [+0.233, +0.330] | 24/24 |
| X_true_pit | 24 | 0.946 | +0.347 [+0.306, +0.387] | 24/24 |

Share of trials better than the present best: {'watch': 0.082, 'trial25': 0.131, 'trial50': 0.17, 'trial': 0.236, 'E_trials': 0.063}

CPU seconds per run: 1.1 on average

Two runs of the same arm in the same valley differ by a standard deviation of 0.029
