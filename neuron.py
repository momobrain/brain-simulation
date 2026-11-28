import matplotlib.pyplot as plt

# Leaky integrate-and-fire neuron
v_rest = -65.0        # resting voltage (mV)
v_thresh = -50.0      # firing threshold (mV)
v_reset = -65.0       # voltage after a spike (mV)
tau = 10.0            # how quickly voltage leaks back to rest (ms)
dt = 1.0              # time step (ms)
input_current = 16.0  # constant input pushing the voltage up

v = v_rest
voltages = []
spikes = []

for t in range(100):
    v += dt * (-(v - v_rest) + input_current) / tau
    if v >= v_thresh:
        spikes.append(t)
        voltages.append(0)   # draw a spike peak on the graph
        v = v_reset
    else:
        voltages.append(v)

print("Spike times (ms):", spikes)

plt.plot(voltages)
plt.axhline(v_thresh, color="red", linestyle="--", label="Threshold")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.title("Leaky integrate-and-fire neuron")
plt.legend()
plt.show()