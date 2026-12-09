from .arc import Arc
from .batch import decode
from .beam import Beam
from .calibration import (
    BatchAlignmentFailure,
    BatchCalibrator,
    BatchCalibration,
    BatchResult,
    Candidate,
    ReferenceAlignment,
    ReferenceFailure,
    RecordingFold,
    calibrate_batch,
)
from .constraints import PrefixConstraint
from .editdist import word_edit_distance
from .grammar import Grammar
from .graphcal import (
    Recording,
    WorkEndpoint,
    calibrate_graph_batch,
    calibrate_graph_batch_streaming,
    enumerate_transcription_candidates,
    iter_alignment_paths,
    reference_alignment,
)
from .limits import EditLimit
from .session import Stream

__all__ = [
    'Arc', 'Beam', 'EditLimit', 'Grammar', 'PrefixConstraint', 'Stream', 'decode',
    # 弧代价校准：整批损失与共享弧代价梯度
    'word_edit_distance',
    'Candidate', 'ReferenceAlignment', 'ReferenceFailure',
    'RecordingFold', 'BatchCalibrator', 'BatchCalibration', 'BatchResult',
    'BatchAlignmentFailure', 'calibrate_batch',
    'Recording', 'WorkEndpoint', 'calibrate_graph_batch',
    'calibrate_graph_batch_streaming',
    'enumerate_transcription_candidates', 'iter_alignment_paths',
    'reference_alignment',
]
