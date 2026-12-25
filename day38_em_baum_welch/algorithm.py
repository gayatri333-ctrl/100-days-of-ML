from math import lgamma
import numpy as np


def logsumexp(a, axis=1):
    """log(sum(exp(a))) computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


# =====================================================================
# EM on the smallest interesting example: two coins with unknown biases
# =====================================================================
# Setup: in each session someone picks coin A or coin B (we are NOT told which),
# flips it n times, and reports only the number of heads.

def _coin_log_joint(heads, n_flips, theta, weights):
    """log P(heads count, coin z) for every session and both coins: shape (sessions, 2)."""
    heads = np.asarray(heads, dtype=float)
    n = np.broadcast_to(np.asarray(n_flips, dtype=float), heads.shape)
    theta = np.clip(np.asarray(theta, dtype=float), 1e-12, 1 - 1e-12)
    log_binom = np.array([lgamma(a + 1) - lgamma(h + 1) - lgamma(a - h + 1) for h, a in zip(heads, n)])
    return (np.log(weights)[None, :] + log_binom[:, None]
            + heads[:, None] * np.log(theta)[None, :] + (n - heads)[:, None] * np.log(1 - theta)[None, :])


def two_coin_log_likelihood(heads, n_flips, theta, weights=(0.5, 0.5)):
    """log P(all the reported head counts), adding up over which coin was used."""
    return float(np.sum(logsumexp(_coin_log_joint(heads, n_flips, theta, np.asarray(weights, dtype=float)), axis=1)))


def two_coin_responsibilities(heads, n_flips, theta, weights=(0.5, 0.5)):
    """E-step: P(coin z | the head count of this session), for every session."""
    log_joint = _coin_log_joint(heads, n_flips, theta, np.asarray(weights, dtype=float))
    return np.exp(log_joint - logsumexp(log_joint, axis=1)[:, None])


def two_coin_lower_bound(heads, n_flips, theta, weights, resp):
    """
    The EM lower bound on the log-likelihood, for ANY parameters theta and a fixed set of responsibilities:

        bound = sum over sessions and coins of  resp * ( log P(heads, coin | theta)  -  log resp )

    By Jensen's inequality this is never above the true log-likelihood. When resp is the exact E-step answer
    for the SAME parameters, the bound equals the log-likelihood exactly (it "touches"). EM alternates
    touching the bound (E-step) and pushing it up (M-step); since the bound sits under the likelihood,
    pushing it up can only push the likelihood up.
    """
    log_joint = _coin_log_joint(heads, n_flips, theta, np.asarray(weights, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy_term = np.where(resp > 0, resp * np.log(resp), 0.0)
    return float(np.sum(resp * log_joint - entropy_term))


def em_two_coins(heads, n_flips, theta_init=(0.6, 0.5), weights_init=(0.5, 0.5), learn_weights=False,
                 n_iter=100, tol=1e-12):
    """
    EM for two coins of unknown bias.
        E-step:  r[i, z] = P(coin z | session i's head count)                  (soft guess of which coin)
        M-step:  theta_z = sum_i r[i, z] * heads_i / sum_i r[i, z] * n_i        (heads / flips, weighted by r)
    If the coin of every session were known, theta_z would simply be total heads / total flips for that coin
    (Day 34). EM does the same thing with fractional membership. Returns a dictionary of results.
    """
    heads = np.asarray(heads, dtype=float)
    n = np.broadcast_to(np.asarray(n_flips, dtype=float), heads.shape)
    theta = np.array(theta_init, dtype=float)
    weights = np.array(weights_init, dtype=float)

    theta_history = [theta.copy()]
    ll_history = [two_coin_log_likelihood(heads, n, theta, weights)]
    for _ in range(n_iter):
        resp = two_coin_responsibilities(heads, n, theta, weights)                     # E-step
        theta = (resp * heads[:, None]).sum(axis=0) / (resp * n[:, None]).sum(axis=0)  # M-step
        if learn_weights:
            weights = resp.mean(axis=0)
        theta_history.append(theta.copy())
        ll_history.append(two_coin_log_likelihood(heads, n, theta, weights))
        if abs(ll_history[-1] - ll_history[-2]) < tol:
            break
    return {
        "theta": theta,
        "weights": weights,
        "theta_history": np.array(theta_history),
        "log_likelihood_history": np.array(ll_history),
        "responsibilities": two_coin_responsibilities(heads, n, theta, weights),
    }


# =====================================================================
# Baum-Welch: EM for a Hidden Markov Model
# =====================================================================
def sample_sequences(start_prob, trans_prob, emit_prob, n_sequences, length, random_state=None):
    """Draw many independent sequences of equal length from an HMM. Returns (hidden states, observations), each (n_sequences, length)."""
    rng = np.random.default_rng(random_state)
    start_prob, trans_prob, emit_prob = (np.asarray(a, dtype=float) for a in (start_prob, trans_prob, emit_prob))
    K, M = emit_prob.shape
    cum_trans, cum_emit = np.cumsum(trans_prob, axis=1), np.cumsum(emit_prob, axis=1)

    states = np.zeros((n_sequences, length), dtype=int)
    obs = np.zeros((n_sequences, length), dtype=int)
    states[:, 0] = np.minimum((rng.random(n_sequences)[:, None] > np.cumsum(start_prob)[None, :]).sum(axis=1), K - 1)
    obs[:, 0] = np.minimum((rng.random(n_sequences)[:, None] > cum_emit[states[:, 0]]).sum(axis=1), M - 1)
    for t in range(1, length):
        states[:, t] = np.minimum((rng.random(n_sequences)[:, None] > cum_trans[states[:, t - 1]]).sum(axis=1), K - 1)
        obs[:, t] = np.minimum((rng.random(n_sequences)[:, None] > cum_emit[states[:, t]]).sum(axis=1), M - 1)
    return states, obs


class HMMBaumWelchScratch:
    """
    Learns the parameters of a Hidden Markov Model from OBSERVATIONS ALONE, using EM (the Baum-Welch algorithm).

    Parameters being learned (the same ones as Day 36):
        start_prob_[i], trans_prob_[i, j], emit_prob_[i, k]

    E-step, using the current parameters and the scaled forward-backward pass from Day 36:
        gamma[t, i]   = P(state_t = i | all observations)                      "how much time is spent in state i"
        xi[t, i, j]   = P(state_t = i, state_{t+1} = j | all observations)     "how often i is followed by j"

    M-step: the supervised counting estimates from Day 36, but with EXPECTED counts instead of real ones:
        start[i]    = sum over sequences of gamma[0, i]
        trans[i, j] = sum over t of xi[t, i, j]                  (normalized over j)
        emit[i, k]  = sum over t with x_t = k of gamma[t, i]     (normalized over k)

    Each round never decreases the likelihood of the observations. The result depends on the starting point
    (local optima), so n_init random restarts are tried and the best is kept.

    Caveat: hidden states have no names. The model's "state 0" might correspond to what you would call
    state 1. Compare learned parameters with the truth only after matching states up.

    Data format: an integer array of shape (n_sequences, length), all sequences the same length (this lets
    the forward and backward passes process every sequence at once). A 1-D array is treated as one sequence.
    smoothing is a tiny pseudo-count that keeps probabilities away from exactly 0.
    """

    def __init__(self, n_states=2, n_symbols=None, n_init=1, max_iter=300, tol=1e-7, smoothing=1e-6,
                 random_state=None, start_init=None, trans_init=None, emit_init=None):
        self.n_states = n_states
        self.n_symbols = n_symbols
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.smoothing = smoothing
        self.random_state = random_state
        self.start_init = start_init
        self.trans_init = trans_init
        self.emit_init = emit_init

        self.start_prob_ = None
        self.trans_prob_ = None
        self.emit_prob_ = None
        self.log_likelihood_history_ = None   # mean log-likelihood PER OBSERVATION after each round (best run)
        self.run_histories_ = None            # the same for every restart
        self.converged_ = False
        self.n_iter_ = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _as_2d(obs):
        obs = np.asarray(obs, dtype=int)
        return obs[None, :] if obs.ndim == 1 else obs

    @staticmethod
    def _forward(obs, pi, A, B):
        """Scaled forward pass for all sequences at once. alpha: (N, T, K), scale: (N, T)."""
        N, T = obs.shape
        alpha = np.zeros((N, T, len(pi)))
        scale = np.zeros((N, T))
        a = pi[None, :] * B[:, obs[:, 0]].T
        for t in range(T):
            if t > 0:
                a = (alpha[:, t - 1] @ A) * B[:, obs[:, t]].T
            total = a.sum(axis=1)
            if np.any(total == 0):
                raise ValueError("an observation has probability 0 under the current parameters")
            scale[:, t] = total
            alpha[:, t] = a / total[:, None]
        return alpha, scale

    @staticmethod
    def _backward(obs, A, B, scale):
        N, T = obs.shape
        beta = np.ones((N, T, A.shape[0]))
        for t in range(T - 2, -1, -1):
            beta[:, t] = ((B[:, obs[:, t + 1]].T * beta[:, t + 1]) @ A.T) / scale[:, t + 1, None]
        return beta

    def _em_round(self, obs, pi, A, B):
        """One E-step and M-step. Returns the new parameters and the log-likelihood of the OLD ones."""
        alpha, scale = self._forward(obs, pi, A, B)
        beta = self._backward(obs, A, B, scale)
        gamma = alpha * beta                                        # (N, T, K)

        K, M = B.shape
        s = self.smoothing
        start_counts = gamma[:, 0].sum(axis=0) + s

        next_emit = B.T[obs[:, 1:]]                                 # (N, T-1, K): B_j(x_{t+1})
        W = next_emit * beta[:, 1:] / scale[:, 1:, None]
        trans_counts = A * np.einsum("nti,ntj->ij", alpha[:, :-1], W) + s   # sum over t of xi[t, i, j]

        emit_counts = np.full((K, M), s)
        for k in range(M):
            emit_counts[:, k] += gamma[obs == k].sum(axis=0)

        return (start_counts / start_counts.sum(),
                trans_counts / trans_counts.sum(axis=1, keepdims=True),
                emit_counts / emit_counts.sum(axis=1, keepdims=True),
                float(np.sum(np.log(scale))))

    def _random_params(self, rng, M):
        K = self.n_states
        return rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K), size=K), rng.dirichlet(np.ones(M), size=K)

    def _run(self, obs, params):
        pi, A, B = params
        n_obs = obs.size
        history, prev, converged, it = [], -np.inf, False, 0
        for it in range(1, self.max_iter + 1):
            pi, A, B, ll = self._em_round(obs, pi, A, B)
            history.append(ll / n_obs)
            if it > 1 and abs(history[-1] - prev) < self.tol:
                converged = True
                break
            prev = history[-1]
        _, scale = self._forward(obs, pi, A, B)
        history.append(float(np.sum(np.log(scale))) / n_obs)      # likelihood of the parameters we return
        return (pi, A, B), history, converged, it

    def fit(self, obs):
        obs = self._as_2d(obs)
        M = self.n_symbols if self.n_symbols is not None else int(obs.max()) + 1
        rng = np.random.default_rng(self.random_state)

        best = None
        self.run_histories_ = []
        for _ in range(self.n_init):
            if self.start_init is not None:
                params = (np.array(self.start_init, dtype=float), np.array(self.trans_init, dtype=float),
                          np.array(self.emit_init, dtype=float))
            else:
                params = self._random_params(rng, M)
            result = self._run(obs, params)
            self.run_histories_.append(result[1])
            if best is None or result[1][-1] > best[1][-1]:
                best = result

        (self.start_prob_, self.trans_prob_, self.emit_prob_), self.log_likelihood_history_, self.converged_, self.n_iter_ = best
        return self

    # ------------------------------------------------------------------
    def score(self, obs):
        """Average log-likelihood per observation."""
        obs = self._as_2d(obs)
        _, scale = self._forward(obs, self.start_prob_, self.trans_prob_, self.emit_prob_)
        return float(np.sum(np.log(scale)) / obs.size)

    def posterior_states(self, obs):
        """gamma for ONE sequence: P(state_t = i | all observations), shape (T, K)."""
        obs = self._as_2d(obs)[:1]
        alpha, scale = self._forward(obs, self.start_prob_, self.trans_prob_, self.emit_prob_)
        beta = self._backward(obs, self.trans_prob_, self.emit_prob_, scale)
        return (alpha * beta)[0]

    def viterbi(self, obs):
        """Most likely hidden path for ONE sequence (same algorithm as Day 36)."""
        obs = self._as_2d(obs)[0]
        T, K = len(obs), self.n_states
        with np.errstate(divide="ignore"):
            log_pi, log_A, log_B = np.log(self.start_prob_), np.log(self.trans_prob_), np.log(self.emit_prob_)
        delta = np.zeros((T, K))
        back = np.zeros((T, K), dtype=int)
        delta[0] = log_pi + log_B[:, obs[0]]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A
            back[t] = np.argmax(scores, axis=0)
            delta[t] = scores[back[t], np.arange(K)] + log_B[:, obs[t]]
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1][path[t + 1]]
        return path


if __name__ == "__main__":
    # ---- 1. The classic two-coin example: 5 sessions of 10 flips, we only see the head counts ----
    heads = [5, 9, 8, 4, 7]
    result = em_two_coins(heads, 10, theta_init=(0.6, 0.5), n_iter=10)
    print("===== Two coins, 5 sessions of 10 flips (we never see which coin was used) =====")
    print("Head counts:", heads)
    print("theta (coin A, coin B) after each EM round:")
    for i in [0, 1, 2, 5, 10]:
        print(f"    round {i:<3} {np.round(result['theta_history'][i], 4)}   log-likelihood {result['log_likelihood_history'][i]:.4f}")
    print("Final probabilities that each session used coin A:", np.round(result["responsibilities"][:, 0], 2))
    print("Log-likelihood never decreased:", bool(np.all(np.diff(result["log_likelihood_history"]) >= -1e-12)))

    # ---- 2. Baum-Welch on a dishonest casino: 40 recordings of 100 rolls, hidden states discarded ----
    true_start = [2 / 3, 1 / 3]
    true_trans = [[0.95, 0.05], [0.10, 0.90]]
    true_emit = [[1 / 6] * 6, [0.1] * 5 + [0.5]]
    states, rolls = sample_sequences(true_start, true_trans, true_emit, n_sequences=40, length=100, random_state=0)

    model = HMMBaumWelchScratch(n_states=2, n_symbols=6, n_init=3, random_state=0).fit(rolls)
    hist = np.array(model.log_likelihood_history_)
    loaded = int(np.argmax(model.emit_prob_[:, 5]))      # the learned state that likes sixes
    fair = 1 - loaded

    print("\n===== Baum-Welch: learning the casino from 40 x 100 rolls, without ever seeing the dice =====")
    print(f"Ran {model.n_iter_} rounds (converged: {model.converged_}); log-likelihood per roll {hist[0]:.4f} -> {hist[-1]:.4f}")
    print("Log-likelihood never decreased:", bool(np.all(np.diff(hist) >= -1e-10)))
    print(f"P(six | loaded die): learned {model.emit_prob_[loaded, 5]:.3f} (true 0.500) | P(six | fair die): learned {model.emit_prob_[fair, 5]:.3f} (true 0.167)")
    print(f"P(fair -> loaded):   learned {model.trans_prob_[fair, loaded]:.3f} (true 0.050) | P(loaded -> fair): learned {model.trans_prob_[loaded, fair]:.3f} (true 0.100)")