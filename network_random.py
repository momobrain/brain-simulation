import random
import matplotlib.pyplot as plt

v_rest, v_thresh, v_reset = -65.0, -50.0, -65.0
tau, dt = 10.0, 1.0

# Probability that each input neuron fires in any given millisecond
p_fire = [0.07, 0.11, 0.09]      # E1, E2, I
names = ["E1 (excitatory)", "E2 (excitatory)", "I (inhibitory)"]

weight_E1 = 5.0
weight_E2 = 6.0
weight_I = 17.0
weights = [weight_E1, weight_E2, -weight_I]

seed = 1                          # change this number to get a different random run
rng = random.Random(seed)

vB = v_rest
voltages_B = []
spikes_B = []
spikes_in = [[], [], []]

for t in range(500):
    # Neuron B leaks toward rest
    vB += dt * (-(vB - v_rest)) / tau

    # Each input neuron fires at random, with its own probability
    for k in range(3):
        if rng.random() < p_fire[k]:
            spikes_in[k].append(t)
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

plt.plot(voltages_B, label=" neuron B")
plt.axhline(v_thresh, color="red", linestyle="--", label="Threshold")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.title(f"Neuron B with random inputs (seed {seed})")
plt.legend()
plt.show()