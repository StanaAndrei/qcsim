import time
import tracemalloc
import numpy as np
from qcsim.core.circuit import QuantumCircuit
import qcsim.core.gates as gates


def check_state(qc: QuantumCircuit, label: str) -> None:
    norm = float(np.sum(qc.probabilities()))
    drift = abs(norm - 1.0)
    print(f"  [{label}] sum(|a|^2) = {norm:.15f}  (drift = {drift:.2e})")
    assert drift < 1e-10, f"Normalization drifted too far: {drift}"


def test_12q_ghz(n: int = 12) -> None:
    print(f"1. {n}-qubit GHZ state + 50,000 shots")
    t0 = time.perf_counter()
    qc = QuantumCircuit(n, seed=42).h(0)
    for q in range(n - 1):
        qc.cnot(q, q + 1)
    t1 = time.perf_counter()

    counts = qc.sample(50_000)
    t2 = time.perf_counter()

    check_state(qc, "GHZ")
    print(f"  Unique outcomes: {list(counts.keys())} -> {counts}")
    print(f"  Circuit time: {(t1 - t0) * 1000:.2f} ms | Sampling time: {(t2 - t1) * 1000:.2f} ms\n")


def test_12q_deep_random(n: int = 12, depth: int = 100) -> None:
    print(f"2. {n}-qubit deep random circuit ({depth} layers, Clifford+T + Paulis)")
    rng = np.random.default_rng(123)
    qc = QuantumCircuit(n, seed=42)

    single_gates = [
        ("H", gates.H),
        ("S", gates.S),
        ("T", gates.T),
        ("X", gates.X),
        ("Y", gates.Y),
        ("Z", gates.Z),
        ("I", gates.I),
    ]

    history: list[tuple[np.ndarray, list[int]]] = []

    tracemalloc.start()
    t0 = time.perf_counter()

    for _ in range(depth):
        # Random single-qubit gate from {H, S, T, X, Y, Z, I} on every qubit
        for q in range(n):
            _, g = single_gates[int(rng.integers(0, len(single_gates)))]
            qc.apply(g, [q])
            history.append((g, [q]))

        # Layer of random (potentially non-adjacent) CNOTs
        perm = rng.permutation(n)
        for i in range(0, n, 2):
            ctrl, targ = int(perm[i]), int(perm[i + 1])
            qc.cnot(ctrl, targ)
            history.append((gates.CNOT, [ctrl, targ]))

    t1 = time.perf_counter()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_gates = len(history)
    print(f"  Applied {total_gates} gates in {(t1 - t0) * 1000:.2f} ms ({(t1 - t0) / total_gates * 1000:.3f} ms/gate)")
    print(f"  Peak Python memory: {peak_bytes / 1024:.1f} KB")
    check_state(qc, "Forward")

    # Apply the exact inverse U^dagger in reverse order -> should return to |000...0>
    # (S and T aren't self-inverse, so .conj().T handles S^dagger and T^dagger cleanly)
    t2 = time.perf_counter()
    for g, targets in reversed(history):
        qc.apply(g.conj().T, targets)
    t3 = time.perf_counter()

    p0 = float(qc.probabilities()[0])
    print(f"  Inverse finished in {(t3 - t2) * 1000:.2f} ms | P(|0...0>) = {p0:.15f}")
    check_state(qc, "Inverse")
    assert p0 > 1.0 - 1e-10, f"Uncompute failed! P(|0...0>) = {p0}"
    print("  PASS: state returned cleanly to |00...0>\n")


def test_12q_sampling_throughput(n: int = 12, shots: int = 200_000) -> None:
    print(f"3. {n}-qubit uniform superposition + {shots:,} shots")
    qc = QuantumCircuit(n, seed=42)
    for q in range(n):
        qc.h(q)

    t0 = time.perf_counter()
    counts = qc.sample(shots)
    t1 = time.perf_counter()

    print(f"  Observed {len(counts)} / {2**n} basis states in {(t1 - t0) * 1000:.2f} ms")
    check_state(qc, "Superposition")


if __name__ == "__main__":
    test_12q_ghz(12)
    test_12q_deep_random(12, depth=100)  # 1,800 gates total
    test_12q_sampling_throughput(12, shots=200_000)