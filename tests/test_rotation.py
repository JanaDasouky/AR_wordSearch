import numpy as np
import pytest
from ar_wordsearch.rotation import rotate_cell, unrotate_cell, rotated_shape, rotate_image


@pytest.mark.parametrize("rows,cols", [(8, 10), (12, 12), (9, 16)])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_cell_mapping_matches_rot90(rows, cols, k):
    A = np.arange(rows * cols).reshape(rows, cols)
    R = rotate_image(A, k)
    assert R.shape == rotated_shape(rows, cols, k)
    for r in range(rows):
        for c in range(cols):
            rr, cc = rotate_cell(r, c, rows, cols, k)
            assert R[rr, cc] == A[r, c]
            assert unrotate_cell(rr, cc, rows, cols, k) == (r, c)