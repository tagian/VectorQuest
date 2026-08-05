from typing import Dict, List

import numpy as np


def build_inverted_file(labels: np.ndarray) -> Dict[int, List[int]]:
    inverted: Dict[int, List[int]] = {}
    for idx, lab in enumerate(labels):
        inverted.setdefault(int(lab), []).append(int(idx))
    return inverted

