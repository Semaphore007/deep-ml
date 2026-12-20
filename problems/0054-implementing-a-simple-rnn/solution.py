import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    Wx = np.array(Wx, dtype=float)
    Wh = np.array(Wh, dtype=float)
    b = np.array(b, dtype=float)
    h = np.array(initial_hidden_state, dtype=float)

    for x_t in input_sequence:
        x_t = np.array(x_t, dtype=float)
        # h_t = tanh(Wx @ x_t + Wh @ h_{t-1} + b)
        h = np.tanh(Wx @ x_t + Wh @ h + b)

    final_hidden_state = h.tolist()
    return final_hidden_state