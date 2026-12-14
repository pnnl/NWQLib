"""Use a qnexus login and the existing project UUID in NWQLIB_NEXUS_PROJECT."""

import os

from _expectation import check_expectation
from nwqlib.backends.nexus import NexusBackend


def test_nexus_h2_emulator(tmp_path):
    backend = NexusBackend(project=os.environ["NWQLIB_NEXUS_PROJECT"], device="H2-1LE",
                           max_input_bytes=1_000_000, max_cost_hqc=0)
    check_expectation(backend, "H2-1LE", tmp_path)
