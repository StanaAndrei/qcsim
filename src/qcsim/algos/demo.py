from qcsim.core.circuit import QuantumCircuit

# Bell state: (|00> + |11>) / sqrt(2)
bell = QuantumCircuit(2, seed=42).h(0).cnot(0, 1)
print("Bell state:", bell)
print("Samples:", bell.sample(1000))

# 3-qubit GHZ state: (|000> + |111>) / sqrt(2)
ghz = QuantumCircuit(3, seed=42).h(0).cnot(0, 1).cnot(1, 2)
print("\nGHZ state:", ghz)
print("Samples:", ghz.sample(1000))
print("Collapsed outcome:", ghz.measure_all())