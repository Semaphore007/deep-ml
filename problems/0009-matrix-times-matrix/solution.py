def matrixmul(a: list[list[int | float]],
              b: list[list[int | float]]) -> list[list[int | float]]:

    if len(a[0]) != len(b):
        return -1

    rows = len(a)
    cols = len(b[0])
    k = len(b)

    c = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            for x in range(k):
                c[i][j] += a[i][x] * b[x][j]

    return c