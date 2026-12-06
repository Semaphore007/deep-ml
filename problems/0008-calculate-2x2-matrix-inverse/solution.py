
def inverse_2x2(matrix: list[list[float]]) -> list[list[float]] | None:
    """
    Calculates the inverse of a 2x2 matrix.
    Returns None if the matrix is not invertible.
    """
    a, b = matrix[0]
    c, d = matrix[1]

    det = a * d - b * c

    if det == 0:
        return None

    return [
        [d / det, -b / det],
        [-c / det, a / det]
    ]

