import random
import matplotlib.pyplot as plt

class Neuron:
    def __init__(self, name="neuron", v_rest=-65.0, v_thresh=-50.0, v_reset=-65.0, tau=10.0):
        self.name = name
        self.v_rest = v_rest
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.tau = tau
        self.v = v_rest
        self.pending = 0.0
        self.voltages = []
        self.spike_times = []

    def receive(self, weight):
        self.pending += weight

    def step(self, t, input_current=0.0, dt=1.0):
        self.v += dt * (-(self.v - self.v_rest) + input_current) / self.tau
        self.v += self.pending
        self.pending = 0.0
        if self.v >= self.v_thresh:
            self.spike_times.append(t)
            self.voltages.append(0)
            self.v = self.v_reset
            return True
        self.voltages.append(self.v)
        return False

# Network settings
N = 100
fraction_excitatory = 0.8
p_connect = 0.1
weight_exc = 3.0
weight_inh = 12.0
p_external = 0.15
weight_external = 4.0
steps = 1000
seed = 1
rng = random.Random(seed)

neurons = [Neuron(f"n{i}") for i in range(N)]
n_exc = int(N * fraction_excitatory)
is_excitatory = [i < n_exc for i in range(N)]

# Random wiring: each possible connection exists with probability p_connect
targets = [[] for _ in range(N)]
for i in range(N):
    for j in range(N):
        if i != j and rng.random() < p_connect:
            targets[i].append(j)

for t in range(steps):
    # Random outside input to every neuron
    for n in neurons:
        if rng.random() < p_external:
            n.receive(weight_external)
    # Update every neuron, note who fired
    fired = [i for i, n in enumerate(neurons) if n.step(t)]
    # Deliver spikes to their targets
    for i in fired:
        w = weight_exc if is_excitatory[i] else -weight_inh
        for j in targets[i]:
            neurons[j].receive(w)

total = sum(len(n.spike_times) for n in neurons)
rate_e = sum(len(neurons[i].spike_times) for i in range(n_exc)) / n_exc * 1000 / steps
rate_i = sum(len(neurons[i].spike_times) for i in range(n_exc, N)) / (N - n_exc) * 1000 / steps
print("Total spikes:", total)
print(f"Average rate: excitatory {rate_e:.1f} Hz, inhibitory {rate_i:.1f} Hz")

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for i, n in enumerate(neurons):
    color = "tab:blue" if is_excitatory[i] else "tab:red"
    axes[0].scatter(n.spike_times, [i] * len(n.spike_times), s=4, color=color)
axes[0].set_ylabel("Neuron number")
axes[0].set_title("Raster plot (blue = excitatory, red = inhibitory)")

counts = [0] * steps
for n in neurons:
    for s in n.spike_times:
        counts[s] += 1
bin_size = 10
binned = [sum(counts[k:k + bin_size]) for k in range(0, steps, bin_size)]
axes[1].bar(range(0, steps, bin_size), binned, width=bin_size)
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Spikes per 10 ms")

plt.tight_layout()
plt.show()