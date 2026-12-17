
sync:
	uv sync

demo:
	uv run -m qcsim.algos.demo

stress12q:
	uv run -m qcsim.algos.stress_test_12qubits

superdense:
	uv run -m qcsim.algos.superdense_coding