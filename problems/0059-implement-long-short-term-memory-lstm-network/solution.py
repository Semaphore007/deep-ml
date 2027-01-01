import numpy as np

class LSTM:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights and biases
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size)

        self.bf = np.zeros((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))

    @staticmethod
    def _sigmoid(z):
        # Clipping avoids overflow warnings in exp
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, x, initial_hidden_state, initial_cell_state):
        """
        Processes a sequence of inputs and returns the hidden states, final hidden state, and final cell state.

        x: (T, input_size) or (T, input_size, 1)
        initial_hidden_state, initial_cell_state: (hidden_size,) or (hidden_size, 1)

        Returns:
            hidden_states: (T, hidden_size, 1)
            h: (hidden_size, 1)
            c: (hidden_size, 1)
        """
        h = np.array(initial_hidden_state, dtype=float).reshape(self.hidden_size, 1)
        c = np.array(initial_cell_state, dtype=float).reshape(self.hidden_size, 1)
        hidden_states = np.zeros((len(x), self.hidden_size, 1))

        for t, x_t in enumerate(x):
            x_t = np.asarray(x_t, dtype=float).reshape(self.input_size, 1)
            z = np.vstack((h, x_t))

            f = self._sigmoid(self.Wf @ z + self.bf)    # forget gate
            i = self._sigmoid(self.Wi @ z + self.bi)    # input gate
            c_tilde = np.tanh(self.Wc @ z + self.bc)    # candidate cell state
            o = self._sigmoid(self.Wo @ z + self.bo)    # output gate

            c = f * c + i * c_tilde
            h = o * np.tanh(c)
            hidden_states[t] = h

        return hidden_states, h, c
