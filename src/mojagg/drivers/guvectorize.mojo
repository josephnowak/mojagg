"""Public façade for the combined-signature ``guvectorize`` driver.

The implementation is split across signature types, tensor descriptors,
planning, and execution modules. Existing callers can continue importing the
public driver surface from this module. The complete behavioral contract is
documented in ``docs/guvectorize.md``: a kernel receives one prepared core
tuple, while this package handles symbolic dimensions, outer broadcasting,
strided read scratch, writable-core validation, and worker scheduling.
"""

from mojagg.core.dispatch import DispatchPolicy
from mojagg.drivers.core_batch import CoreBatch
from mojagg.drivers.core_split import CoreSplit
from mojagg.drivers.guvectorize_layout import (
    DimArray,
    GUVectorizePlan,
    MAX_RANK,
    OperandPlan,
    align_up_64,
    outer_offset,
)
from mojagg.drivers.core_view import AnyCoreView, CoreView, signature_specs
from mojagg.drivers.guvectorize_execute import guvectorize
from mojagg.drivers.guvectorize_plan import (
    CoreBindings,
    plan_signature,
)
from mojagg.drivers.guvectorize_meta import OperandMeta, OperandSpec
from mojagg.drivers.guvectorize_schedule import GUFuncSchedule, OuterSchedule
from mojagg.drivers.output_init import OutputInit
from mojagg.drivers.guvectorize_spec import (
    AxisSpec,
    BoolArray,
    CoreDim,
    CoreSpec,
    CoreSpecProtocol,
    Dim,
    FixedDim,
    Flat,
    GUFuncKernel,
)
