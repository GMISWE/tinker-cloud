"""The faults backends share."""
import math
import pickle

from tinkercloud.training.backends.common.errors import NonFiniteGradNorm


def test_a_non_finite_norm_fault_reads_the_same_after_it_crosses_a_process():
    """A rank raises it in its own process. An exception that formats its message in its constructor
    is rebuilt from that message and reads "grad norm is grad norm is inf; ..." at the backend."""
    fault = NonFiniteGradNorm(math.inf)
    assert str(fault) == "grad norm is inf; the optimizer step was not taken and the grads were zeroed"
    assert str(pickle.loads(pickle.dumps(fault))) == str(fault)
