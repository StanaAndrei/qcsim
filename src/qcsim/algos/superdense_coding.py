from qcsim.core.circuit import QuantumCircuit


def superdense_coding(bits: str, seed: int | None = None) -> tuple[str, QuantumCircuit]:
    """Send a 2-bit classical message using 1 qubit and a shared Bell pair."""
    if bits not in {"00", "01", "10", "11"}:
        raise ValueError(f"Expected 2-bit string ('00', '01', '10', '11'), got {bits!r}")

    qc = QuantumCircuit(2, seed=seed)

    # 1. Shared entanglement: create Bell pair (|00> + |11>) / sqrt(2)
    #    Alice gets qubit 0, Bob gets qubit 1.
    qc.h(0).cnot(0, 1)

    # 2. Alice encodes her 2 classical bits onto qubit 0
    if bits == "00":
        qc.i(0)           # Wait: if you didn't add .i() to QuantumCircuit, use: qc.apply(gates.I, [0])
    elif bits == "01":
        qc.x(0)
    elif bits == "10":
        qc.z(0)
    elif bits == "11":
        qc.x(0).z(0)      # Equivalent to Y up to a global phase

    # 3. Bob receives qubit 0 and decodes both qubits
    qc.cnot(0, 1).h(0)

    # 4. Measure both qubits to recover Alice's message
    received = qc.measure_all()
    return received, qc


if __name__ == "__main__":
    print("Superdense Coding Test (all 4 messages):")
    for msg in ["00", "01", "10", "11"]:
        received, qc = superdense_coding(msg, seed=42)
        status = "PASS" if received == msg else "FAIL"
        print(f"  Sent: {msg} -> Received: {received}  [{status}]  (state: {qc})")