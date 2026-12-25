import numpy as np
import matplotlib.pyplot as plt

from algorithm import (
    em_two_coins,
    two_coin_log_likelihood,
    two_coin_responsibilities,
    two_coin_lower_bound,
    HMMBaumWelchScratch,
    sample_sequences,
)

# =====================================================================
# PART 1: Why EM works, checked on the smallest example (two coins)
# =====================================================================
heads = np.array([5, 9, 8, 4, 7])
n_flips = 10
result = em_two_coins(heads, n_flips, theta_init=(0.6, 0.5), n_iter=10)
equal = (0.5, 0.5)

theta_t = result["theta_history"][0]
theta_next = result["theta_history"][1]
resp0 = two_coin_responsibilities(heads, n_flips, theta_t, equal)    # the E-step at the starting parameters

ll_t = two_coin_log_likelihood(heads, n_flips, theta_t, equal)
bound_t = two_coin_lower_bound(heads, n_flips, theta_t, equal, resp0)
bound_next = two_coin_lower_bound(heads, n_flips, theta_next, equal, resp0)
ll_next = two_coin_log_likelihood(heads, n_flips, theta_next, equal)

rng = np.random.default_rng(0)
largest_gap = -np.inf
for _ in range(2000):
    th = rng.uniform(0.01, 0.99, 2)
    gap = two_coin_lower_bound(heads, n_flips, th, equal, resp0) - two_coin_log_likelihood(heads, n_flips, th, equal)
    largest_gap = max(largest_gap, gap)

print("===== Part 1: Why EM never makes things worse (5 sessions of 10 flips; we only see the head counts) =====")
print(f"Starting parameters {theta_t}. Final after 10 rounds: {np.round(result['theta'], 4)} (the textbook answer is about 0.80 and 0.52).")
print(f"\nOne round, in four numbers:")
print(f"    log-likelihood at the starting parameters:           {ll_t:.4f}")
print(f"    lower bound built by the E-step, at those parameters: {bound_t:.4f}   (touches the likelihood: difference {abs(ll_t - bound_t):.1e})")
print(f"    lower bound at the M-step's new parameters:           {bound_next:.4f}   (the M-step pushed the BOUND up)")
print(f"    true log-likelihood at the new parameters:            {ll_next:.4f}   (sits above the bound, so it rose too)")
print(f"Over 2000 random parameter settings, the largest (bound minus log-likelihood) was {largest_gap:.2e}: the bound is never above the truth.")
print("That sandwich (bound touches at the old parameters, never exceeds the truth elsewhere) is the whole proof.")

# Bigger simulation: compare EM with what you would get if you KNEW which coin was used
rng = np.random.default_rng(3)
n_sessions, flips_per = 200, 20
true_theta = np.array([0.8, 0.3])
true_weights = np.array([0.6, 0.4])
coin = rng.choice(2, size=n_sessions, p=true_weights)
sim_heads = rng.binomial(flips_per, true_theta[coin])

sim = em_two_coins(sim_heads, flips_per, theta_init=(0.6, 0.4), learn_weights=True, n_iter=500, tol=1e-12)
oracle_theta = np.array([sim_heads[coin == z].sum() / (flips_per * np.sum(coin == z)) for z in range(2)])
oracle_weights = np.bincount(coin) / n_sessions

print(f"\n{n_sessions} sessions of {flips_per} flips, using two coins of bias {true_theta} chosen with probabilities {true_weights}:")
print(f"{'':<28}{'coin A bias':<14}{'coin B bias':<14}{'P(coin A)':<10}")
print(f"{'truth':<28}{true_theta[0]:<14.3f}{true_theta[1]:<14.3f}{true_weights[0]:<10.3f}")
print(f"{'known coins (just count)':<28}{oracle_theta[0]:<14.3f}{oracle_theta[1]:<14.3f}{oracle_weights[0]:<10.3f}")
print(f"{'EM (coins hidden)':<28}{sim['theta'][0]:<14.3f}{sim['theta'][1]:<14.3f}{sim['weights'][0]:<10.3f}")
print("EM lands close to the estimate you could only make with the labels, using the head counts alone.")

# =====================================================================
# PART 2: Baum-Welch learns the casino from the rolls alone
# =====================================================================
true_start = np.array([2 / 3, 1 / 3])
true_trans = np.array([[0.95, 0.05], [0.10, 0.90]])
true_emit = np.array([[1 / 6] * 6, [0.1] * 5 + [0.5]])
FAIR, LOADED = 0, 1

train_states, train_rolls = sample_sequences(true_start, true_trans, true_emit, n_sequences=60, length=100, random_state=1)
test_states, test_rolls = sample_sequences(true_start, true_trans, true_emit, n_sequences=60, length=100, random_state=2)

bw = HMMBaumWelchScratch(n_states=2, n_symbols=6, n_init=5, random_state=0).fit(train_rolls)
learned_loaded = int(np.argmax(bw.emit_prob_[:, 5]))      # states have no built-in names: call the one that likes sixes "loaded"
learned_fair = 1 - learned_loaded
order = [learned_fair, learned_loaded]                     # learned states re-ordered as (fair, loaded)
learned_trans = bw.trans_prob_[np.ix_(order, order)]
learned_emit = bw.emit_prob_[order]
learned_start = bw.start_prob_[order]

true_model = HMMBaumWelchScratch(n_states=2, n_symbols=6)
true_model.start_prob_, true_model.trans_prob_, true_model.emit_prob_ = true_start, true_trans, true_emit

print("\n===== Part 2: Baum-Welch on 60 recordings of 100 rolls (the dice are never revealed) =====")
print(f"Best of 5 random starts, {bw.n_iter_} rounds (converged: {bw.converged_})")
print(f"{'':<26}{'learned':<12}{'true':<10}")
print(f"{'P(six | loaded die)':<26}{learned_emit[LOADED, 5]:<12.3f}{true_emit[LOADED, 5]:<10.3f}")
print(f"{'P(six | fair die)':<26}{learned_emit[FAIR, 5]:<12.3f}{true_emit[FAIR, 5]:<10.3f}")
print(f"{'P(fair -> loaded)':<26}{learned_trans[FAIR, LOADED]:<12.3f}{true_trans[FAIR, LOADED]:<10.3f}")
print(f"{'P(loaded -> fair)':<26}{learned_trans[LOADED, FAIR]:<12.3f}{true_trans[LOADED, FAIR]:<10.3f}")
print(f"{'P(start with loaded)':<26}{learned_start[LOADED]:<12.3f}{true_start[LOADED]:<10.3f}")

alt_start = bw.start_prob_.copy()
alt_start[learned_loaded], alt_start[learned_fair] = true_start[LOADED], true_start[FAIR]
alt = HMMBaumWelchScratch(n_states=2, n_symbols=6)
alt.start_prob_, alt.trans_prob_, alt.emit_prob_ = alt_start, bw.trans_prob_, bw.emit_prob_
cost_of_truth = (bw.score(train_rolls) - alt.score(train_rolls)) * train_rolls.size
began_loaded = np.mean(train_states[:, 0] == LOADED)
print(f"\nThe start probability is the weakest-determined parameter. In these data {began_loaded:.0%} of the 60 recordings really began loaded,")
print(f"but only 60 starting states carry any information about it, and that information arrives indirectly. Swapping in the true value")
print(f"({true_start[LOADED]:.3f}) would lower the total log-likelihood of all {train_rolls.size} training rolls by just {cost_of_truth:.1f}: the data barely distinguish the two.")

print("\nAverage log-likelihood per roll (higher is better):")
print(f"{'':<30}{'training rolls':<18}{'new rolls it has not seen':<26}")
print(f"{'learned parameters':<30}{bw.score(train_rolls):<18.4f}{bw.score(test_rolls):<26.4f}")
print(f"{'the TRUE parameters':<30}{true_model.score(train_rolls):<18.4f}{true_model.score(test_rolls):<26.4f}")
print("On the training rolls the learned model can edge past the truth (it has fitted their quirks); on new rolls the truth wins.")

n_decode = 40
acc_learned = acc_true = 0
for i in range(n_decode):
    learned_path = (bw.viterbi(test_rolls[i]) == learned_loaded).astype(int)
    true_path = true_model.viterbi(test_rolls[i])
    acc_learned += np.mean(learned_path == test_states[i])
    acc_true += np.mean(true_path == test_states[i])
print(f"\nCatching the loaded die on {n_decode} unseen recordings (Viterbi decoding, accuracy per roll):")
print(f"    with the parameters learned from rolls alone: {acc_learned / n_decode:.3f}")
print(f"    with the TRUE parameters:                     {acc_true / n_decode:.3f}")
print("The true parameters are the best possible only ON AVERAGE; a difference of a point either way on 40 recordings is noise.")

# =====================================================================
# PART 3: Local optima
# =====================================================================
n_runs = 12
run_lls = []
for seed in range(n_runs):
    m = HMMBaumWelchScratch(n_states=2, n_symbols=6, n_init=1, random_state=seed).fit(train_rolls)
    run_lls.append(m.log_likelihood_history_[-1])
run_lls = np.array(run_lls)
best_ll = run_lls.max()
reached = run_lls > best_ll - 1e-4

print(f"\n===== Part 3: {n_runs} separate runs from different random starts =====")
print(f"Best log-likelihood per roll: {best_ll:.4f} | worst: {run_lls.min():.4f} | runs reaching the best optimum: {reached.sum()} of {n_runs}")
values, counts = np.unique(np.round(run_lls, 3), return_counts=True)
print("Distinct final values and how many runs ended there:")
for v, c in zip(values[::-1], counts[::-1]):
    print(f"    {v:.3f}  x {c}")
print("Like Day 37's mixtures, Baum-Welch finds a local optimum, so random restarts are standard practice.")

# =====================================================================
# PART 4: What hiding the states costs
# =====================================================================
def match_to_truth(trans, emit):
    loaded = int(np.argmax(emit[:, 5]))
    order = [1 - loaded, loaded]
    return trans[np.ix_(order, order)], emit[order]


def supervised_estimate(states, obs, alpha=1.0):
    """Counting with KNOWN states (Day 36), with smoothing."""
    trans = np.full((2, 2), alpha)
    emit = np.full((2, 6), alpha)
    for s_seq, o_seq in zip(states, obs):
        for t in range(len(s_seq)):
            emit[s_seq[t], o_seq[t]] += 1
            if t > 0:
                trans[s_seq[t - 1], s_seq[t]] += 1
    return trans / trans.sum(axis=1, keepdims=True), emit / emit.sum(axis=1, keepdims=True)


sizes = [5, 20, 80, 200]
bw_err_trans, bw_err_emit, sup_err_trans, sup_err_emit = [], [], [], []
print("\n===== Part 4: Learning with hidden states versus known states (largest absolute error in the parameters) =====")
print(f"{'sequences':<11}{'rolls':<8}{'Baum-Welch (states hidden)':<34}{'counting (states known)':<28}")
print(f"{'':<19}{'transitions':<14}{'emissions':<14}{'transitions':<14}{'emissions':<14}")
for i, size in enumerate(sizes):
    states_i, rolls_i = sample_sequences(true_start, true_trans, true_emit, size, 100, random_state=500 + i)
    m = HMMBaumWelchScratch(n_states=2, n_symbols=6, n_init=3, random_state=i).fit(rolls_i)
    t_hat, e_hat = match_to_truth(m.trans_prob_, m.emit_prob_)
    t_sup, e_sup = supervised_estimate(states_i, rolls_i)
    bw_err_trans.append(np.max(np.abs(t_hat - true_trans)))
    bw_err_emit.append(np.max(np.abs(e_hat - true_emit)))
    sup_err_trans.append(np.max(np.abs(t_sup - true_trans)))
    sup_err_emit.append(np.max(np.abs(e_sup - true_emit)))
    print(f"{size:<11}{size * 100:<8}{bw_err_trans[-1]:<14.4f}{bw_err_emit[-1]:<14.4f}{sup_err_trans[-1]:<14.4f}{sup_err_emit[-1]:<14.4f}")
print("Both trend downward with more data, though single rows are noisy (each number is a maximum over several entries from one random sample).")
print("Hiding the states costs accuracy at moderate sizes (compare the columns at 20 and 80 recordings); by 200 recordings the two are comparable.")
print("And Baum-Welch needs no labels at all.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: two coins ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

axes[0].plot(result["theta_history"][:, 0], marker="o", color="navy", label="coin A bias")
axes[0].plot(result["theta_history"][:, 1], marker="s", color="darkorange", label="coin B bias")
axes[0].set_xlabel("EM round")
axes[0].set_ylabel("estimated probability of heads")
axes[0].set_title("Five sessions: the estimates settle in a few rounds")
axes[0].legend()

grid_a = np.linspace(0.02, 0.98, 300)
ll_slice = np.array([two_coin_log_likelihood(heads, n_flips, [a, theta_t[1]], equal) for a in grid_a])
bound_slice = np.array([two_coin_lower_bound(heads, n_flips, [a, theta_t[1]], equal, resp0) for a in grid_a])
axes[1].plot(grid_a, ll_slice, color="seagreen", linewidth=2, label="true log-likelihood")
axes[1].plot(grid_a, bound_slice, color="crimson", linewidth=2, linestyle="--", label="lower bound built by the E-step")
axes[1].scatter([theta_t[0]], [ll_t], color="black", zorder=4, s=60, label="current parameters (they touch)")
axes[1].scatter([theta_next[0]], [bound_next], color="crimson", zorder=4, s=60, marker="^", label="M-step: top of the bound")
axes[1].scatter([theta_next[0]], [ll_next], color="seagreen", zorder=4, s=60, marker="^", label="likelihood there: higher still")
axes[1].set_ylim(min(ll_slice.min(), -30), ll_slice.max() + 1.5)
axes[1].set_xlabel("coin A bias (coin B held at 0.5)")
axes[1].set_ylabel("log-likelihood")
axes[1].set_title("How EM climbs: maximize a bound that touches from below")
axes[1].legend(fontsize=8, loc="lower center")

axes[2].plot(sim["log_likelihood_history"], color="seagreen", marker="o", markersize=3)
axes[2].set_xlabel("EM round")
axes[2].set_ylabel("log-likelihood")
axes[2].set_title(f"{n_sessions} simulated sessions: the likelihood only goes up")
plt.suptitle("Day 38: The Idea Behind EM, on Two Coins")
plt.tight_layout()
plt.savefig("day38_em_two_coins.png")
plt.show()

# ---- Figure 2: Baum-Welch ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

for hist in bw.run_histories_:
    axes[0].plot(hist, color="lightgray")
axes[0].plot(bw.log_likelihood_history_, color="navy", linewidth=2, label="best of 5 starts")
axes[0].axhline(true_model.score(train_rolls), color="crimson", linestyle="--", label="the true parameters")
axes[0].set_xlabel("EM round")
axes[0].set_ylabel("average log-likelihood per roll")
axes[0].set_title("Baum-Welch: every start climbs (gray = the other starts)")
axes[0].legend()

faces = np.arange(1, 7)
width = 0.2
axes[1].bar(faces - 1.5 * width, true_emit[FAIR], width, color="lightsteelblue", label="fair die: truth")
axes[1].bar(faces - 0.5 * width, learned_emit[FAIR], width, color="steelblue", label="fair die: learned")
axes[1].bar(faces + 0.5 * width, true_emit[LOADED], width, color="lightsalmon", label="loaded die: truth")
axes[1].bar(faces + 1.5 * width, learned_emit[LOADED], width, color="crimson", label="loaded die: learned")
axes[1].set_xlabel("die face")
axes[1].set_ylabel("probability")
axes[1].set_title("What the model learned about the two dice, from the rolls alone")
axes[1].legend(fontsize=8)

axes[2].loglog(sizes, bw_err_emit, marker="o", color="crimson", label="Baum-Welch, emissions")
axes[2].loglog(sizes, bw_err_trans, marker="o", color="navy", label="Baum-Welch, transitions")
axes[2].loglog(sizes, sup_err_emit, marker="s", color="crimson", linestyle="--", alpha=0.6, label="known states, emissions")
axes[2].loglog(sizes, sup_err_trans, marker="s", color="navy", linestyle="--", alpha=0.6, label="known states, transitions")
axes[2].set_xlabel("number of recordings (100 rolls each)")
axes[2].set_ylabel("largest absolute error in the parameters")
axes[2].set_title("The price of hidden states")
axes[2].legend(fontsize=8)
plt.suptitle("Day 38: Baum-Welch Learns a Hidden Markov Model from Observations Alone")
plt.tight_layout()
plt.savefig("day38_baum_welch.png")
plt.show()