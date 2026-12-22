import numpy as np
import matplotlib.pyplot as plt

from algorithm import (
    HiddenMarkovModelScratch,
    brute_force_likelihood,
    brute_force_best_path,
)

FAIR, LOADED = 0, 1


def path_log_prob(hmm, obs, path):
    """log of the joint probability of one hidden path and the observations (in log space, so long paths are fine)."""
    lp = np.log(hmm.start_prob[path[0]]) + np.log(hmm.emit_prob[path[0], obs[0]])
    for t in range(1, len(obs)):
        lp += np.log(hmm.trans_prob[path[t - 1], path[t]]) + np.log(hmm.emit_prob[path[t], obs[t]])
    return lp


# =====================================================================
# PART 1: Are the fast algorithms exact? Compare with brute force on random models
# =====================================================================
rng = np.random.default_rng(0)
n_checks = 100
like_ok = path_ok = 0
for _ in range(n_checks):
    random_hmm = HiddenMarkovModelScratch(
        rng.dirichlet(np.ones(3)),
        rng.dirichlet(np.ones(3), size=3),
        rng.dirichlet(np.ones(4), size=3),
    )
    _, obs = random_hmm.sample(6, random_state=int(rng.integers(1_000_000_000)))
    like_ok += np.isclose(np.exp(random_hmm.log_likelihood(obs)), brute_force_likelihood(random_hmm, obs))
    _, viterbi_lp = random_hmm.viterbi(obs)
    _, best_p = brute_force_best_path(random_hmm, obs)
    path_ok += np.isclose(np.exp(viterbi_lp), best_p)

print("===== Part 1: Fast algorithms vs brute force =====")
print(f"{n_checks} random 3-state models, each with a length-6 sequence (3^6 = 729 hidden paths to try):")
print(f"    forward algorithm matches the sum over all paths:        {like_ok} / {n_checks}")
print(f"    Viterbi matches the best path found by trying them all:  {path_ok} / {n_checks}")
print("(Viterbi is compared by probability rather than by path, since two paths can tie.)")

# =====================================================================
# PART 2: The dishonest casino
# =====================================================================
casino = HiddenMarkovModelScratch(
    start_prob=[2 / 3, 1 / 3],
    trans_prob=[[0.95, 0.05],     # a fair die is swapped for the loaded one about once in 20 rolls
                [0.10, 0.90]],    # the loaded die is swapped back about once in 10 rolls
    emit_prob=[[1 / 6] * 6,       # fair: every face equally likely
               [0.1] * 5 + [0.5]],  # loaded: a six half the time
)
true_states, rolls = casino.sample(300, random_state=4)

viterbi_path, _ = casino.viterbi(rolls)
gamma = casino.posterior_states(rolls)
posterior_path = np.argmax(gamma, axis=1)

# A per-roll classifier that ignores the sequence: uses only P(loaded | this roll) with the long-run state mix
stationary = np.array([2 / 3, 1 / 3])
p_loaded_given_roll = (stationary[LOADED] * casino.emit_prob[LOADED, rolls]) / (
    stationary[FAIR] * casino.emit_prob[FAIR, rolls] + stationary[LOADED] * casino.emit_prob[LOADED, rolls])
per_roll_path = (p_loaded_given_roll > 0.5).astype(int)


def report(name, pred):
    acc = np.mean(pred == true_states)
    recall = np.mean(pred[true_states == LOADED] == LOADED)
    flagged = pred == LOADED
    precision = np.mean(true_states[flagged] == LOADED) if flagged.any() else float("nan")
    print(f"{name:<48}{acc:<12.3f}{recall:<22.3f}{precision:<10.3f}")


print(f"\n===== Part 2: Catching the casino from {len(rolls)} rolls ({np.mean(true_states == LOADED):.0%} of them were actually loaded) =====")
print(f"{'method':<48}{'accuracy':<12}{'loaded rolls caught':<22}{'precision':<10}")
report("always say 'fair'", np.zeros_like(true_states))
report("per-roll rule (ignores the sequence)", per_roll_path)
report("Viterbi (best whole path)", viterbi_path)
report("posterior decoding (best state at each time)", posterior_path)
print("The per-roll rule only ever flags sixes. The HMM also uses the fact that states persist: a run of")
print("sixes is evidence, and so is a long stretch with none.")

lp_viterbi = path_log_prob(casino, rolls, viterbi_path)
lp_post = path_log_prob(casino, rolls, posterior_path)
lp_true = path_log_prob(casino, rolls, true_states)
print(f"\nLog joint probability of each path under the model:")
print(f"    Viterbi path: {lp_viterbi:.2f} | posterior-decoded path: {lp_post:.2f} | the TRUE path: {lp_true:.2f}")
print(f"The two decodings differ at {np.sum(viterbi_path != posterior_path)} of {len(rolls)} positions. Viterbi always has the highest joint probability;")
print("posterior decoding instead maximizes the expected number of correct individual states.")
print("(The true path always scores at or below Viterbi's: Viterbi returns the highest-scoring path there is, and the truth is just the path that happened.)")

# =====================================================================
# PART 3: Why the forward algorithm rescales
# =====================================================================
long_states, long_rolls = casino.sample(3000, random_state=1)

a = casino.start_prob * casino.emit_prob[:, long_rolls[0]]
first_zero = None
for t in range(1, len(long_rolls)):
    a = (a @ casino.trans_prob) * casino.emit_prob[:, long_rolls[t]]   # NO rescaling
    if a.sum() == 0.0:
        first_zero = t + 1
        break

_, scale = casino.forward(long_rolls)
cum_log10 = np.cumsum(np.log10(scale))
ll = casino.log_likelihood(long_rolls)
fair_only_ll = len(long_rolls) * np.log(1 / 6)

print(f"\n===== Part 3: A sequence of {len(long_rolls)} rolls =====")
print(f"Unscaled forward algorithm: the probability underflows to exactly 0.0 after {first_zero} rolls and stays there.")
print(f"Scaled forward algorithm:   log-likelihood = {ll:.1f}  (that is a probability of about 10^{ll / np.log(10):.0f})")
print(f"A casino that always used the fair die would give a log-likelihood of {fair_only_ll:.1f}.")
print(f"The HMM explains these rolls better by {(ll - fair_only_ll) / len(long_rolls):.3f} nats per roll, because the loaded stretches have too many sixes to be chance.")

# =====================================================================
# PART 4: Learning the parameters from sequences whose hidden states are known
# =====================================================================
print("\n===== Part 4: Estimating the casino's parameters by counting (smoothing alpha = 1) =====")
print(f"{'rolls seen':<13}{'largest error in transitions':<32}{'largest error in emissions':<30}{'decoding accuracy on the 300 test rolls':<10}")
sizes = [50, 200, 1000, 5000, 20000]
err_A, err_B = [], []
estimates = {}
for i, n in enumerate(sizes):
    train_states, train_obs = casino.sample(n, random_state=100 + i)
    est = HiddenMarkovModelScratch.fit_supervised([train_states], [train_obs], n_states=2, n_symbols=6, alpha=1.0)
    estimates[n] = est
    err_A.append(np.max(np.abs(est.trans_prob - casino.trans_prob)))
    err_B.append(np.max(np.abs(est.emit_prob - casino.emit_prob)))
    est_path, _ = est.viterbi(rolls)
    print(f"{n:<13}{err_A[-1]:<32.4f}{err_B[-1]:<30.4f}{np.mean(est_path == true_states):<10.3f}")
best_est = estimates[sizes[-1]]
print(f"\nWith {sizes[-1]} rolls: P(loaded -> fair) estimated {best_est.trans_prob[LOADED, FAIR]:.3f} (true 0.100), "
      f"P(six | loaded) estimated {best_est.emit_prob[LOADED, 5]:.3f} (true 0.500).")
print("This needed the true hidden states. Without them you need Baum-Welch (Day 38).")

# =====================================================================
# PLOTS
# =====================================================================
window = slice(0, 200)
t_axis = np.arange(len(rolls))[window]
loaded_now = true_states[window] == LOADED


def shade_loaded(ax):
    """Shade the stretches where the loaded die was really in use."""
    in_run, start = False, 0
    for t, flag in zip(t_axis, loaded_now):
        if flag and not in_run:
            in_run, start = True, t
        if not flag and in_run:
            ax.axvspan(start - 0.5, t - 0.5, color="salmon", alpha=0.3)
            in_run = False
    if in_run:
        ax.axvspan(start - 0.5, t_axis[-1] + 0.5, color="salmon", alpha=0.3)


fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
shade_loaded(axes[0])
axes[0].scatter(t_axis, rolls[window] + 1, c=np.where(rolls[window] == 5, "crimson", "steelblue"), s=18)
axes[0].set_ylabel("die roll")
axes[0].set_title("What you see: the rolls (red dots are sixes). Salmon = the loaded die was really in use")

shade_loaded(axes[1])
axes[1].plot(t_axis, gamma[window, LOADED], color="navy")
axes[1].axhline(0.5, color="gray", linestyle="--")
axes[1].set_ylabel("P(loaded | all rolls)")
axes[1].set_ylim(-0.05, 1.05)
axes[1].set_title("What the HMM infers: the probability that the die was loaded at each roll (forward-backward)")

shade_loaded(axes[2])
axes[2].step(t_axis, viterbi_path[window] + 0.04, where="mid", color="navy", label="Viterbi path")
axes[2].step(t_axis, true_states[window] - 0.04, where="mid", color="crimson", linestyle="--", label="true state")
axes[2].set_yticks([0, 1])
axes[2].set_yticklabels(["fair", "loaded"])
axes[2].set_xlabel("roll number")
axes[2].legend(loc="center right")
axes[2].set_title("The single most likely sequence of dice (Viterbi) against the truth")

plt.suptitle("Day 36: Catching the Dishonest Casino")
plt.tight_layout()
plt.savefig("day36_casino_decoding.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].loglog(sizes, err_A, marker="o", color="steelblue", label="largest error in the transition matrix")
axes[0].loglog(sizes, err_B, marker="s", color="crimson", label="largest error in the emission matrix")
axes[0].set_xlabel("rolls used for counting")
axes[0].set_ylabel("largest absolute error")
axes[0].set_title("Counting recovers the casino's secrets as data grows")
axes[0].legend()

axes[1].plot(np.arange(1, len(long_rolls) + 1), cum_log10, color="seagreen", label="scaled forward algorithm: log10 P(rolls so far)")
axes[1].axhline(-308, color="black", linestyle="--", label="smallest number a float can hold (about 10^-308)")
if first_zero is not None:
    axes[1].axvline(first_zero, color="crimson", linestyle=":", label=f"unscaled version dies at roll {first_zero}")
axes[1].set_xlabel("number of rolls")
axes[1].set_ylabel("log10 of the probability")
axes[1].set_title("Why the forward algorithm rescales")
axes[1].legend(fontsize=8)

plt.suptitle("Day 36: Learning and Numerical Stability")
plt.tight_layout()
plt.savefig("day36_learning_and_underflow.png")
plt.show()