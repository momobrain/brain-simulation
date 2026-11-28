import matplotlib.pyplot as plt

v_rest, v_thresh, v_reset = -65.0, -50.0, -65.0
tau, dt = 10.0, 1.0

input_to_A = 20.0   # constant input, only neuron A gets this
weight = 12.0        # how big a push each A-spike gives B (mV)

vA, vB = v_rest, v_rest
voltages_A, voltages_B = [], []
spikes_A, spikes_B = [], []

for t in range(200):
    # Neuron A: driven by constant input
    vA += dt * (-(vA - v_rest) + input_to_A) / tau
    a_fired = False
    if vA >= v_thresh:
        a_fired = True
        spikes_A.append(t)
        voltages_A.append(0)
        vA = v_reset
    else:
        voltages_A.append(vA)

    # Neuron B: no input of its own, just leaks
    vB += dt * (-(vB - v_rest)) / tau
    if a_fired:
        vB += weight   # the synapse: A's spike pushes B up
    if vB >= v_thresh:
        spikes_B.append(t)
        voltages_B.append(0)
        vB = v_reset
    else:
        voltages_B.append(vB)

print("A spikes:", spikes_A)
print("B spikes:", spikes_B)

plt.plot(voltages_A, label="Neuron A")
plt.plot(voltages_B, label="Neuron B")
plt.axhline(v_thresh, color="red", linestyle="--", label="Threshold")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.legend()
plt.show()