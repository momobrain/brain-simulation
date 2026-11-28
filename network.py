import matplotlib.pyplot as plt

v_rest, v_thresh, v_reset = -65.0, -50.0, -65.0
tau, dt = 10.0, 1.0

# Three input neurons, each with its own constant input
inputs = [20.0, 25.0, 22.0]       # E1, E2, I
names = ["E1 (excitatory)", "E2 (excitatory)", "I (inhibitory)"]

# How each input neuron affects B (negative = pushes B down)
weight_E1 = 6.0
weight_E2 = 6.0
weight_I = 3.0
weights = [weight_E1, weight_E2, -weight_I]

v = [v_rest, v_rest, v_rest]      # voltages of the 3 input neurons
vB = v_rest                       # voltage of neuron B
voltages_B = []
spikes_B = []
spikes_in = [[], [], []]

for t in range(500):
    fired = [False, False, False]

    # Update each input neuron
    for k in range(3):
        v[k] += dt * (-(v[k] - v_rest) + inputs[k]) / tau
        if v[k] >= v_thresh:
            fired[k] = True
            spikes_in[k].append(t)
            v[k] = v_reset

    # Update neuron B: it leaks, then receives pushes from any neuron that fired
    vB += dt * (-(vB - v_rest)) / tau
    for k in range(3):
        if fired[k]:
            vB += weights[k]

    if vB >= v_thresh:
        spikes_B.append(t)
        voltages_B.append(0)
        vB = v_reset
    else:
        voltages_B.append(vB)

for k in range(3):
    print(names[k], "fired", len(spikes_in[k]), "times")
print("B fired", len(spikes_B), "times:", spikes_B)

plt.plot(voltages_B, label="Neuron B")
plt.axhline(v_thresh, color="red", linestyle="--", label="Threshold")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.title("Neuron B: two excitatory inputs, one inhibitory")
plt.legend()
plt.show()