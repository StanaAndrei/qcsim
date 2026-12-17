import numpy as np
import qcsim.core.gates as gates


class QuantumCircuit:
    """Minimal statevector simulator. Qubit 0 is the leftmost (MSB) bit."""

    def __init__(self, n_qubits: int, seed: int | None = None):
        if n_qubits < 1:
            raise ValueError("n_qubits must be at least 1")
        self.n_qubits = n_qubits
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2 ** n_qubits, dtype=np.complex128)
        self.state[0] = 1.0  # Start in |00...0>

    def apply(self, gate: np.ndarray, targets: list[int]) -> "QuantumCircuit":
        """Apply an arbitrary k-qubit gate matrix to the given target qubits."""
        k = len(targets)
        if gate.shape != (2**k, 2**k):
            raise ValueError(f"Expected gate shape {(2**k, 2**k)}, got {gate.shape}")
        if len(set(targets)) != k or any(not (0 <= q < self.n_qubits) for q in targets):
            raise ValueError(f"Invalid target qubits: {targets}")

        tensor = self.state.reshape((2,) * self.n_qubits)
        gate_tensor = gate.reshape((2,) * (2 * k))

        # Contract gate input axes (k..2k-1) with the target qubit axes
        res = np.tensordot(gate_tensor, tensor, axes=(list(range(k, 2 * k)), targets))
        # Move the new output axes (0..k-1) back to the target positions
        self.state = np.moveaxis(res, list(range(k)), targets).reshape(-1)
        return self

    # Convenience wrappers (chainable)
    def i(self, q: int) -> "QuantumCircuit": return self.apply(gates.I, [q])
    def h(self, q: int) -> "QuantumCircuit": return self.apply(gates.H, [q])
    def x(self, q: int) -> "QuantumCircuit": return self.apply(gates.X, [q])
    def y(self, q: int) -> "QuantumCircuit": return self.apply(gates.Y, [q])
    def z(self, q: int) -> "QuantumCircuit": return self.apply(gates.Z, [q])
    def s(self, q: int) -> "QuantumCircuit": return self.apply(gates.S, [q])
    def t(self, q: int) -> "QuantumCircuit": return self.apply(gates.T, [q])
    def rx(self, q: int, theta: float) -> "QuantumCircuit": return self.apply(gates.rx(theta), [q])
    def ry(self, q: int, theta: float) -> "QuantumCircuit": return self.apply(gates.ry(theta), [q])
    def rz(self, q: int, theta: float) -> "QuantumCircuit": return self.apply(gates.rz(theta), [q])
    def cnot(self, ctrl: int, target: int) -> "QuantumCircuit": return self.apply(gates.CNOT, [ctrl, target])
    def cz(self, q1: int, q2: int) -> "QuantumCircuit": return self.apply(gates.CZ, [q1, q2])
    def swap(self, q1: int, q2: int) -> "QuantumCircuit": return self.apply(gates.SWAP, [q1, q2])

    def probabilities(self) -> np.ndarray:
        return np.abs(self.state) ** 2

    def sample(self, shots: int = 1024) -> dict[str, int]:
        """Sample measurement outcomes without collapsing self.state."""
        indices = self.rng.choice(len(self.state), size=shots, p=self.probabilities())
        counts: dict[str, int] = {}
        for idx in indices:
            bitstr = format(idx, f"0{self.n_qubits}b")
            counts[bitstr] = counts.get(bitstr, 0) + 1
        return dict(sorted(counts.items()))

    def measure_all(self) -> str:
        """Measure all qubits and collapse self.state to the observed basis state."""
        idx = int(self.rng.choice(len(self.state), p=self.probabilities()))
        self.state = np.zeros_like(self.state)
        self.state[idx] = 1.0
        return format(idx, f"0{self.n_qubits}b")

    def __repr__(self) -> str:
        terms = []
        for i, amp in enumerate(self.state):
            if abs(amp) > 1e-10:
                bitstr = format(i, f"0{self.n_qubits}b")
                terms.append(f"({amp.real:.3f}{amp.imag:+.3f}j)|{bitstr}>")
        return " + ".join(terms)