import matplotlib.pyplot as plt

v_rest, v_thresh, v_reset = -65.0, -50.0, -65.0
tau, dt = 10.0, 1.0

def count_spikes(input_current, steps=1000):
    v = v_rest
    spikes = 0
    for t in range(steps):
        v += dt * (-(v - v_rest) + input_current) / tau
        if v >= v_thresh:
            spikes += 1
            v = v_reset
    return spikes

inputs = range(0, 101, 10)
rates = [count_spikes(i) for i in inputs]

plt.plot(inputs, rates, marker="o")
plt.xlabel("Input current")
plt.ylabel("Spikes per second")
plt.title("Firing rate vs. input")
plt.show()