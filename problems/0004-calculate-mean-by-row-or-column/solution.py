def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    if mode == 'row':
        means = [sum(row) / len(row) for row in matrix]
    elif mode == 'column':
        n_rows = len(matrix)
        means = [sum(col) / n_rows for col in zip(*matrix)]
    else:
        raise ValueError("Mode must be 'row' or 'column'")
    return means