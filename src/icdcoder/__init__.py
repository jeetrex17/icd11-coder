"""Proposes ICD-11 codes for outpatient consult notes."""

__version__ = "0.1.0"

from .coder import Coder, Decision  # noqa: E402,F401
from .index import CodeIndex  # noqa: E402,F401
from .local import Analysis, LocalCoder, Unit  # noqa: E402,F401
from .mms import MMS  # noqa: E402,F401
from .patient import Patient, read_patient  # noqa: E402,F401
from .text import read_note  # noqa: E402,F401
