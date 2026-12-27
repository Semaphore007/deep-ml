def compressed_col_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix into its Compressed Column Sparse (CSC) representation.

    :param dense_matrix: List of lists representing the dense matrix
    :return: Tuple of (values, row indices, column pointer)
    """
    values = []
    row_indices = []
    col_pointer = [0]

    rows = len(dense_matrix)
    cols = len(dense_matrix[0]) if rows else 0

    for c in range(cols):
        for r in range(rows):
            if dense_matrix[r][c] != 0:
                values.append(dense_matrix[r][c])
                row_indices.append(r)
        col_pointer.append(len(values))

    return values, row_indices, col_pointer
