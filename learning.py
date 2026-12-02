import random
import matplotlib.pyplot as plt

v_rest, v_thresh, v_reset = -65.0, -50.0, -65.0
tau, dt = 10.0, 1.0

n_together = 2
n_alone = 2
n = n_together + n_alone
p_together = 0.03
p_alone = 0.03
learning_rate = 0.02
w_max = 14.0
trace_tau = 20.0
steps = 30000
seed = 2
rng = random.Random(seed)

weights = [5.0] * n
total_weight = sum(weights)
trace = [0.0] * n
vB = v_rest
voltages_B = []
spikes_B = []
shared_events = []
history = []

for t in range(steps):
    vB += dt * (-(vB - v_rest)) / tau
    shared_event = rng.random() < p_together
    if shared_event:
        shared_events.append(t)
    for k in range(n):
        trace[k] *= (1 - 1 / trace_tau)
        if k < n_together:
            fired = shared_event
        else:
            fired = rng.random() < p_alone
        if fired:
            vB += weights[k]
            trace[k] += 1.0
    if vB >= v_thresh:
        spikes_B.append(t)
        voltages_B.append(0)
        vB = v_reset
        for k in range(n):
            weights[k] += learning_rate * trace[k]
        s = sum(weights)
        weights = [min(w_max, w * total_weight / s) for w in weights]
    else:
        voltages_B.append(vB)
    if t % 100 == 0:
        history.append(list(weights))

print("B fired", len(spikes_B), "times in total")
print("Final weights:", [round(w, 2) for w in weights])

window = 500
early = (0, window)
late = (steps - window, steps)

fig = plt.figure(figsize=(13, 6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])

# Left: weights over time
ax_w = fig.add_subplot(gs[:, 0])
labels = ["Input 0 (together)", "Input 1 (together)", "Input 2 (alone)", "Input 3 (alone)"]
ax_w.plot([h[0] for h in history], label=labels[0], linewidth=4, alpha=0.5)
ax_w.plot([h[1] for h in history], label=labels[1], linestyle="--")
ax_w.plot([h[2] for h in history], label=labels[2])
ax_w.plot([h[3] for h in history], label=labels[3])
ax_w.set_xlabel("Time (x100 ms)")
ax_w.set_ylabel("Weight")
ax_w.set_title("Connection weights onto B")
ax_w.legend()

# Right: neuron B's voltage, early and late
for row, (name, (a, b)) in enumerate([("Start of learning", early), ("End of learning", late)]):
    ax = fig.add_subplot(gs[row, 1])
    ax.plot(range(a, b), voltages_B[a:b], color="tab:blue")
    ax.axhline(v_thresh, color="red", linestyle="--", linewidth=1)
    for s in shared_events:
        if a <= s < b:
            ax.axvline(s, color="green", alpha=0.25, linewidth=1)
    ax.set_title(f"Neuron B voltage: {name} (ms {a}-{b})")
    ax.set_ylabel("Voltage (mV)")
    if row == 1:
        ax.set_xlabel("Time (ms)")

plt.tight_layout()
plt.show()