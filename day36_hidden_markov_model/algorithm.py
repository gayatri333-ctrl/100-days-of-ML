import itertools
import numpy as np


class HiddenMarkovModelScratch:
    """
    A Hidden Markov Model with discrete observations.

        start_prob[i]     = P(first hidden state is i)
        trans_prob[i, j]  = P(next state is j | current state is i)
        emit_prob[i, k]   = P(observe symbol k | hidden state is i)

    Hidden states form a Markov chain (the next state depends only on the current one),
    and each state emits an observation. We only get to SEE the observations.

    Three questions, three algorithms:

      1. How likely is this observation sequence?        -> forward algorithm
         There are K^T possible hidden paths, far too many to add up one by one. The forward
         algorithm reuses work: alpha_t(j) = P(x_1..x_t, state_t = j), built from alpha_{t-1}.
         Cost: O(T * K^2). We rescale alpha at every step (dividing by its sum) so the
         numbers never underflow (the same problem log-space solved on Day 31). The product of
         the scale factors is exactly the probability of the whole sequence.

      2. What was the single most likely hidden path?    -> Viterbi
         Same dynamic program as the forward algorithm, with "max" in place of "sum", plus
         back-pointers to recover the path. Done in log space.

      3. What was the hidden state at each time, given ALL the observations?  -> forward-backward
         gamma[t, i] = P(state_t = i | x_1..x_T). The backward pass carries information from
         the FUTURE observations back to each time step.

    Note that 2 and 3 can disagree: Viterbi returns the best whole PATH, while gamma lets you pick
    the most probable state at each time separately.

    Observations are integers 0 .. n_symbols - 1.
    """

    def __init__(self, start_prob, trans_prob, emit_prob):
        self.start_prob = np.asarray(start_prob, dtype=float)
        self.trans_prob = np.asarray(trans_prob, dtype=float)
        self.emit_prob = np.asarray(emit_prob, dtype=float)
        self.n_states = len(self.start_prob)
        self.n_symbols = self.emit_prob.shape[1]

        if self.trans_prob.shape != (self.n_states, self.n_states) or self.emit_prob.shape[0] != self.n_states:
            raise ValueError("shapes of start_prob, trans_prob and emit_prob do not agree")
        for name, arr in [("start_prob", self.start_prob.reshape(1, -1)), ("trans_prob", self.trans_prob), ("emit_prob", self.emit_prob)]:
            if not np.allclose(arr.sum(axis=1), 1.0):
                raise ValueError(f"every row of {name} must sum to 1")

    # ------------------------------------------------------------------
    # 1. Forward algorithm (scaled)
    # ------------------------------------------------------------------
    def forward(self, obs):
        """
        Returns (alpha_hat, scale).
            alpha_hat[t, j] = P(state_t = j | x_1..x_t)   (rows sum to 1)
            scale[t]        = P(x_t | x_1..x_{t-1})
        The probability of the whole sequence is the product of all the scale factors.
        """
        obs = np.asarray(obs, dtype=int)
        T = len(obs)
        alpha = np.zeros((T, self.n_states))
        scale = np.zeros(T)

        a = self.start_prob * self.emit_prob[:, obs[0]]
        for t in range(T):
            if t > 0:
                a = (alpha[t - 1] @ self.trans_prob) * self.emit_prob[:, obs[t]]
            total = a.sum()
            if total == 0:
                raise ValueError(f"the observation at position {t} has probability 0 under this model")
            scale[t] = total
            alpha[t] = a / total
        return alpha, scale

    def log_likelihood(self, obs):
        """log P(observations), summing log scale factors instead of multiplying tiny probabilities."""
        _, scale = self.forward(obs)
        return float(np.sum(np.log(scale)))

    # ------------------------------------------------------------------
    # 3. Forward-backward (posterior state probabilities)
    # ------------------------------------------------------------------
    def backward(self, obs, scale):
        """Scaled backward pass, using the scale factors from forward()."""
        obs = np.asarray(obs, dtype=int)
        T = len(obs)
        beta = np.ones((T, self.n_states))
        for t in range(T - 2, -1, -1):
            beta[t] = self.trans_prob @ (self.emit_prob[:, obs[t + 1]] * beta[t + 1]) / scale[t + 1]
        return beta

    def posterior_states(self, obs):
        """gamma[t, i] = P(state_t = i | ALL observations). Each row sums to 1."""
        alpha, scale = self.forward(obs)
        beta = self.backward(obs, scale)
        return alpha * beta

    # ------------------------------------------------------------------
    # 2. Viterbi
    # ------------------------------------------------------------------
    def viterbi(self, obs):
        """Returns (most likely hidden path, its log probability jointly with the observations)."""
        obs = np.asarray(obs, dtype=int)
        T, K = len(obs), self.n_states
        with np.errstate(divide="ignore"):   # log(0) = -inf is fine here
            log_pi = np.log(self.start_prob)
            log_A = np.log(self.trans_prob)
            log_B = np.log(self.emit_prob)

        delta = np.zeros((T, K))             # best log probability of any path ending in each state
        back = np.zeros((T, K), dtype=int)   # which previous state that best path came from
        delta[0] = log_pi + log_B[:, obs[0]]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A          # scores[i, j]: come from i, go to j
            back[t] = np.argmax(scores, axis=0)
            delta[t] = scores[back[t], np.arange(K)] + log_B[:, obs[t]]

        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1][path[t + 1]]
        return path, float(np.max(delta[-1]))

    # ------------------------------------------------------------------
    # Generating data
    # ------------------------------------------------------------------
    def sample(self, length, random_state=None):
        """Generate (hidden states, observations) from the model."""
        rng = np.random.default_rng(random_state)
        states = np.zeros(length, dtype=int)
        obs = np.zeros(length, dtype=int)
        states[0] = rng.choice(self.n_states, p=self.start_prob)
        obs[0] = rng.choice(self.n_symbols, p=self.emit_prob[states[0]])
        for t in range(1, length):
            states[t] = rng.choice(self.n_states, p=self.trans_prob[states[t - 1]])
            obs[t] = rng.choice(self.n_symbols, p=self.emit_prob[states[t]])
        return states, obs

    # ------------------------------------------------------------------
    # Estimating the parameters when the hidden states ARE known
    # ------------------------------------------------------------------
    @classmethod
    def fit_supervised(cls, state_seqs, obs_seqs, n_states, n_symbols, alpha=1.0):
        """
        Maximum likelihood estimation by counting (Day 34), with alpha pseudo-counts so an
        event never seen in the data does not get probability exactly 0 (Day 32's smoothing).

            start:       how often each state began a sequence
            transition:  how often state i was followed by state j
            emission:    how often state i produced symbol k

        Learning the parameters from observations ALONE (states unknown) is Baum-Welch,
        an application of the EM algorithm, which Day 38 covers.
        """
        start = np.full(n_states, float(alpha))
        trans = np.full((n_states, n_states), float(alpha))
        emit = np.full((n_states, n_symbols), float(alpha))
        for states, obs in zip(state_seqs, obs_seqs):
            start[states[0]] += 1
            for t in range(len(states)):
                emit[states[t], obs[t]] += 1
                if t > 0:
                    trans[states[t - 1], states[t]] += 1
        return cls(start / start.sum(),
                   trans / trans.sum(axis=1, keepdims=True),
                   emit / emit.sum(axis=1, keepdims=True))


# ----------------------------------------------------------------------
# Brute-force versions, only feasible for tiny sequences: used to check the fast algorithms
# ----------------------------------------------------------------------
def path_probability(hmm, obs, path):
    """Joint probability of one specific hidden path and the observations."""
    p = hmm.start_prob[path[0]] * hmm.emit_prob[path[0], obs[0]]
    for t in range(1, len(obs)):
        p *= hmm.trans_prob[path[t - 1], path[t]] * hmm.emit_prob[path[t], obs[t]]
    return p


def brute_force_likelihood(hmm, obs):
    """P(observations): add up the probability of every possible hidden path (K^T of them)."""
    return sum(path_probability(hmm, obs, path)
               for path in itertools.product(range(hmm.n_states), repeat=len(obs)))


def brute_force_best_path(hmm, obs):
    """The best hidden path, found by trying all K^T of them."""
    best = max(itertools.product(range(hmm.n_states), repeat=len(obs)),
               key=lambda path: path_probability(hmm, obs, path))
    return np.array(best), path_probability(hmm, obs, best)


if __name__ == "__main__":
    # A classic textbook example: you only know what a friend did each day, never the weather.
    states = ["Rainy", "Sunny"]
    activities = ["walk", "shop", "clean"]
    hmm = HiddenMarkovModelScratch(
        start_prob=[0.6, 0.4],
        trans_prob=[[0.7, 0.3],
                    [0.4, 0.6]],
        emit_prob=[[0.1, 0.4, 0.5],    # Rainy: mostly shops or cleans
                   [0.6, 0.3, 0.1]],   # Sunny: mostly walks
    )
    obs = np.array([0, 1, 2])   # walk, shop, clean

    print("Observed activities:", [activities[o] for o in obs])

    fast = np.exp(hmm.log_likelihood(obs))
    slow = brute_force_likelihood(hmm, obs)
    print(f"\nP(observations): forward algorithm {fast:.6f} | adding up all {hmm.n_states ** len(obs)} hidden paths {slow:.6f}")

    path, log_p = hmm.viterbi(obs)
    best_path, best_p = brute_force_best_path(hmm, obs)
    print(f"Viterbi path:     {[states[s] for s in path]}   joint probability {np.exp(log_p):.5f}")
    print(f"Brute-force path: {[states[s] for s in best_path]}   joint probability {best_p:.5f}")

    gamma = hmm.posterior_states(obs)
    print("\nP(weather | all three observations):")
    print(f"{'day':<6}{'activity':<10}" + "".join(f"{s:<9}" for s in states))
    for t in range(len(obs)):
        print(f"{t + 1:<6}{activities[obs[t]]:<10}" + "".join(f"{gamma[t, i]:<9.3f}" for i in range(2)))
    print("Each row sums to 1:", np.allclose(gamma.sum(axis=1), 1.0))

    hidden, seen = hmm.sample(8, random_state=0)
    print("\nA sequence sampled from the model:")
    print("  true weather:", [states[s] for s in hidden])
    print("  activities:  ", [activities[o] for o in seen])