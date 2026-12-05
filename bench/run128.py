#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run128.py -- thin wrapper kept for the existing bench scripts.

The driver now lives in qcsel.engine128; import it from there.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qcsel.engine128 import (  # noqa: F401,E402
    LIB, arr, c_dblp, c_u64p, hf_mask, mask_to_pair, run,
)
