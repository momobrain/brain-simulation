import random
import zlib
import matplotlib.pyplot as plt

# ---------- The neuron (same as before) ----------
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

# ---------- A toy fly mushroom body ----------
# Based on the real circuit:
#   Kenyon cells (KC)  -> excite the APL neuron and the output neurons (MBONs)
#   APL (GABA)         -> inhibits all Kenyon cells (feedback inhibition)
#   Dopamine neurons   -> weaken KC->MBON connections for the KCs active at that moment
class MushroomBody:
    def __init__(self, n_kc=200, odor_size=60, w_in=5.0, w_kc_apl=1.5, w_apl_kc=8.0,
                 w_mbon=2.0, depress=0.3, p_lo=0.03, p_hi=0.5, seed=1):
        self.rng = random.Random(seed)
        self.n_kc = n_kc
        self.odor_size = odor_size
        self.w_in = w_in
        self.w_kc_apl = w_kc_apl
        self.w_apl_kc = w_apl_kc
        self.apl_on = True
        self.depress = depress
        self.p_lo = p_lo
        self.p_hi = p_hi
        self.w_approach = [w_mbon] * n_kc   # KC -> approach MBON
        self.w_avoid = [w_mbon] * n_kc      # KC -> avoid MBON
        self.initial = w_mbon
        self.odors = {}
        self.history = []

    def odor(self, name):
        # Each odor name always maps to the same random set of Kenyon cells
        if name not in self.odors:
            orng = random.Random(zlib.crc32(name.encode()))
            cells = orng.sample(range(self.n_kc), self.odor_size)
            self.odors[name] = {k: orng.uniform(self.p_lo, self.p_hi) for k in cells}
        return self.odors[name]

    def present(self, name, punish=False, reward=False, duration=200):
        drive = self.odor(name)
        kcs = [Neuron() for _ in range(self.n_kc)]
        apl, approach, avoid = Neuron(), Neuron(), Neuron()
        for t in range(duration):
            for k, p in drive.items():
                if self.rng.random() < p:
                    kcs[k].receive(self.w_in)
            fired = [k for k in range(self.n_kc) if kcs[k].step(t)]
            for k in fired:
                apl.receive(self.w_kc_apl)
                approach.receive(self.w_approach[k])
                avoid.receive(self.w_avoid[k])
            if apl.step(t) and self.apl_on:
                for k in range(self.n_kc):
                    kcs[k].receive(-self.w_apl_kc)
            approach.step(t)
            avoid.step(t)
        active = [k for k in range(self.n_kc) if kcs[k].spike_times]
        if punish:      # dopamine "bad" signal: weaken KC -> approach
            for k in active:
                self.w_approach[k] *= (1 - self.depress)
        if reward:      # dopamine "good" signal: weaken KC -> avoid
            for k in active:
                self.w_avoid[k] *= (1 - self.depress)
        return kcs, apl, approach, avoid

    def reset(self):
        self.w_approach = [self.initial] * self.n_kc
        self.w_avoid = [self.initial] * self.n_kc
        self.history = []

# ---------- Show what happened ----------
def smell(name, mb):
    kcs, apl, approach, avoid = mb.present(name)
    n_active = sum(1 for k in kcs if k.spike_times)
    a, v = len(approach.spike_times), len(avoid.spike_times)
    print(f'\n  Smelling "{name}":')
    print(f"  Kenyon cells that fired: {n_active} of {mb.n_kc}")
    print(f"  APL (inhibition) spikes: {len(apl.spike_times)}  [APL {'on' if mb.apl_on else 'off'}]")
    print(f"  Approach neuron: {'#' * a} {a}")
    print(f"  Avoid neuron:    {'#' * v} {v}")
    if a - v > 5:
        print("  -> The fly would APPROACH this smell.")
    elif v - a > 5:
        print("  -> The fly would AVOID this smell.")
    else:
        print("  -> No clear preference (neutral).")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    row = 0
    for k in range(mb.n_kc):
        if kcs[k].spike_times:
            axes[0].scatter(kcs[k].spike_times, [row] * len(kcs[k].spike_times), s=6, color="tab:green")
            row += 1
    axes[0].set_ylabel("Active Kenyon cells")
    axes[0].set_title(f'Kenyon cell activity for "{name}" ({n_active} of {mb.n_kc} cells fired)')
    for r, (label, neuron, color) in enumerate([("APL", apl, "tab:purple"),
                                                ("Approach", approach, "tab:blue"),
                                                ("Avoid", avoid, "tab:red")]):
        axes[1].scatter(neuron.spike_times, [r] * len(neuron.spike_times), s=14, color=color)
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(["APL", "Approach", "Avoid"])
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_title("APL and output neurons")
    plt.tight_layout()
    plt.show()

def train(name, mb, kind, trials=3):
    for _ in range(trials):
        mb.present(name, punish=(kind == "punish"), reward=(kind == "reward"))
    mb.history.append(f"{kind} {name}")
    what = "punishment" if kind == "punish" else "reward"
    print(f'  Paired "{name}" with {what} ({trials} trials). Now smell it again!')

# ---------- Main program ----------
mb = MushroomBody()
print("Toy fruit fly mushroom body.")
print("Commands:")
print("  smell <word>    the fly smells an odor (any word works)")
print("  punish <word>   pair that odor with punishment (3 trials)")
print("  reward <word>   pair that odor with reward (3 trials)")
print("  apl on / apl off    turn the inhibitory APL neuron on or off")
print("  reset           forget everything")
print("  quit")
print("(Close each graph window to continue.)")

while True:
    text = input("\n> ").strip().lower()
    parts = text.split()
    if not parts:
        continue
    cmd = parts[0]
    if cmd == "quit":
        break
    elif cmd == "reset":
        mb.reset()
        print("  Memory cleared.")
    elif cmd == "apl" and len(parts) == 2 and parts[1] in ("on", "off"):
        mb.apl_on = (parts[1] == "on")
        print(f"  APL is now {parts[1]}.")
    elif cmd in ("smell", "punish", "reward") and len(parts) == 2 and parts[1].isalpha():
        if cmd == "smell":
            smell(parts[1], mb)
        else:
            train(parts[1], mb, cmd)
    else:
        print("  I did not understand that. Try: smell apple")