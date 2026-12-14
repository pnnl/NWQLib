"""Submit to IonQ's hosted simulator using the direct account in NWQLIB_IONQ_API_KEY."""

from _expectation import check_expectation
from nwqlib.backends.ionq import IonQBackend


def test_ionq_forte_simulator(tmp_path):
    backend = IonQBackend(device="simulator", noise_model="forte-1",
                          max_input_bytes=1_000_000, max_response_bytes=1_000_000)
    check_expectation(backend, "simulator:forte-1", tmp_path)
