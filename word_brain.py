import random
import matplotlib.pyplot as plt

# ---------- The neuron ----------
class Neuron:
    def __init__(self, v_rest=-65.0, v_thresh=-50.0, v_reset=-65.0, tau=10.0):
        self.v_rest = v_rest
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.tau = tau
        self.v = v_rest
        self.pending = 0.0
        self.spike_times = []

    def receive(self, weight):
        self.pending += weight

    def step(self, t, input_current=0.0, dt=1.0):
        self.v += dt * (-(self.v - self.v_rest) + input_current) / self.tau
        self.v += self.pending
        self.pending = 0.0
        if self.v >= self.v_thresh:
            self.spike_times.append(t)
            self.v = self.v_reset
            return True
        return False

# ---------- How words become neuron activity ----------
# One input neuron for every (position, letter) pair, e.g. "a at position 1".
MAX_LEN = 8
LETTERS = "abcdefghijklmnopqrstuvwxyz"
N_FEATURES = MAX_LEN * 26

def encode(word):
    features = []
    for pos, ch in enumerate(word[:MAX_LEN]):
        if ch in LETTERS:
            features.append(pos * 26 + LETTERS.index(ch))
    return features

def feature_name(f):
    return f"{LETTERS[f % 26]}@{f // 26 + 1}"

# ---------- The network ----------
class WordBrain:
    def __init__(self, n_out=12, total_weight=20.0, lateral_inhibition=15.0,
                 p_input=0.1, learning_rate=0.05, seed=0):
        self.rng = random.Random(seed)
        self.n_out = n_out
        self.total_weight = total_weight
        self.lateral = lateral_inhibition
        self.p_input = p_input
        self.lr = learning_rate
        # weights[o][f] = how strongly input feature f drives output neuron o
        self.weights = [[total_weight / N_FEATURES] * N_FEATURES for _ in range(n_out)]
        self.names = [None] * n_out      # which word each output neuron stands for

    def present(self, word, teacher=None, learn=False, duration=200):
        features = encode(word)
        outputs = [Neuron() for _ in range(self.n_out)]
        input_spikes = {f: [] for f in features}
        trace = {f: 0.0 for f in features}
        for t in range(duration):
            for f in features:
                trace[f] *= 0.95
                if self.rng.random() < self.p_input:
                    input_spikes[f].append(t)
                    trace[f] += 1.0
                    for o in range(self.n_out):
                        outputs[o].receive(self.weights[o][f])
            fired = []
            for o in range(self.n_out):
                drive = 30.0 if (teacher is not None and o == teacher) else 0.0
                if outputs[o].step(t, drive):
                    fired.append(o)
            for o in fired:
                for q in range(self.n_out):
                    if q != o:
                        outputs[q].receive(-self.lateral)   # winner-take-all
                if learn:
                    for f in features:
                        self.weights[o][f] += self.lr * trace[f]   # Hebbian
                    s = sum(self.weights[o])
                    self.weights[o] = [w * self.total_weight / s for w in self.weights[o]]
        return outputs, input_spikes

    def teach(self, word, epochs=4):
        if word in self.names:
            slot = self.names.index(word)
        elif None in self.names:
            slot = self.names.index(None)
            self.names[slot] = word
        else:
            return False
        for _ in range(epochs):
            self.present(word, teacher=slot, learn=True)
        return True

# ---------- Show what happened ----------
def show(word, brain, outputs, input_spikes, duration=200):
    taught = [o for o in range(brain.n_out) if brain.names[o] is not None]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    feats = list(input_spikes.keys())
    for row, f in enumerate(feats):
        axes[0].scatter(input_spikes[f], [row] * len(input_spikes[f]), s=10, color="tab:green")
    axes[0].set_yticks(range(len(feats)))
    axes[0].set_yticklabels([feature_name(f) for f in feats])
    axes[0].set_title(f'Input neurons for "{word}" (letter@position)')

    counts = {o: len(outputs[o].spike_times) for o in taught}
    winner = max(counts, key=counts.get) if counts else None
    for row, o in enumerate(taught):
        color = "tab:red" if (o == winner and counts[o] > 0) else "tab:blue"
        axes[1].scatter(outputs[o].spike_times, [row] * len(outputs[o].spike_times), s=14, color=color)
    axes[1].set_yticks(range(len(taught)))
    axes[1].set_yticklabels([brain.names[o] for o in taught])
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_title("Output neurons (one per learned word)")
    plt.tight_layout()
    plt.show()

def respond(word, brain):
    outputs, input_spikes = brain.present(word)
    taught = [o for o in range(brain.n_out) if brain.names[o] is not None]
    counts = {o: len(outputs[o].spike_times) for o in taught}
    print()
    for o in taught:
        print(f"  {brain.names[o]:10s} {'#' * counts[o]} {counts[o]}")
    best = max(counts, key=counts.get)
    if counts[best] >= 5:
        print(f'  -> The network recognizes "{brain.names[best]}"')
    elif counts[best] >= 1:
        print(f'  -> Weak response, maybe "{brain.names[best]}" (not sure)')
    else:
        print("  -> No output neuron responded. Unknown word.")
    show(word, brain, outputs, input_spikes)

# ---------- Main program ----------
brain = WordBrain()
print("Teaching the brain its first words...")
for w in ["apple", "banana", "grape", "cherry", "lemon"]:
    brain.teach(w)
print("Done. It knows: apple, banana, grape, cherry, lemon")
print("Type a word to see how the neurons react.")
print("Type 'teach <word>' to teach it a new word, or 'quit' to stop.")
print("(Close each graph window to continue.)")

while True:
    text = input("\n> ").strip().lower()
    if text == "quit":
        break
    if text.startswith("teach "):
        new_word = text.split(" ", 1)[1].strip()
        if new_word and all(c in LETTERS for c in new_word):
            if brain.teach(new_word):
                print(f'Learned "{new_word}".')
            else:
                print("No free output neurons left.")
        else:
            print("Please use letters only.")
    elif text and all(c in LETTERS for c in text):
        respond(text, brain)
    else:
        print("Please type letters only.")