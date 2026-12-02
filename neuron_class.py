class Neuron:
    def __init__(self, name="neuron", v_rest=-65.0, v_thresh=-50.0, v_reset=-65.0, tau=10.0):
        self.name = name
        self.v_rest = v_rest
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.tau = tau
        self.v = v_rest          # current voltage
        self.pending = 0.0       # pushes waiting to be applied
        self.voltages = []       # voltage history (for plotting)
        self.spike_times = []    # when this neuron fired

    def receive(self, weight):
        """Another neuron fired: store its push until the next step."""
        self.pending += weight

    def step(self, t, input_current=0.0, dt=1.0):
        """Advance the neuron by one millisecond. Returns True if it fired."""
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


# Demo 1: two neurons, A drives B (same as two_neurons.py with weight 12)
A = Neuron("A")
B = Neuron("B")
for t in range(200):
    if A.step(t, input_current=20.0):
        B.receive(12.0)
    B.step(t)
print("A spikes:", A.spike_times)
print("B spikes:", B.spike_times)

# Demo 2: five neurons, each with a different input
population = [Neuron(f"n{i}") for i in range(5)]
currents = [10, 15, 20, 25, 30]
for t in range(1000):
    for neuron, current in zip(population, currents):
        neuron.step(t, input_current=current)
for neuron, current in zip(population, currents):
    print(neuron.name, "input", current, "->", len(neuron.spike_times), "spikes")

    import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# Top: Demo 1, neurons A and B
axes[0].plot(A.voltages, label="Neuron A")
axes[0].plot(B.voltages, label="Neuron B")
axes[0].axhline(-50, color="red", linestyle="--", label="Threshold")
axes[0].set_ylabel("Voltage (mV)")
axes[0].set_title("A drives B (weight 12)")
axes[0].legend()

# Bottom: Demo 2, five neurons with different inputs (first 200 ms)
for neuron, current in zip(population, currents):
    axes[1].plot(neuron.voltages[:200], label=f"input {current}")
axes[1].axhline(-50, color="red", linestyle="--")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Voltage (mV)")
axes[1].set_title("Five neurons, different inputs")
axes[1].legend(fontsize=8, ncol=5)

plt.tight_layout()
plt.show()