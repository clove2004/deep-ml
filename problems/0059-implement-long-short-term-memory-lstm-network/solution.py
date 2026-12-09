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

    def forward(self, x, initial_hidden_state, initial_cell_state):
        """
        Processes a sequence of inputs and returns the hidden states, final hidden state, and final cell state.
        """
        def sigmoid(u):
            return 1/(1 + np.exp(-u))
        
        T, D = x.shape
        H = self.hidden_size
        outputs = np.zeros((T, H, 1), dtype=float)
        h_cur = initial_hidden_state
        c_cur = initial_cell_state
        for t in range (T):
            z_t = np.concatenate((h_cur, x[t].reshape(D, 1)), axis=0)

            f_t = sigmoid(self.Wf @ z_t + self.bf)
            i_t = sigmoid(self.Wi @ z_t + self.bi)
            c_that = np.tanh(self.Wc @ z_t + self.bc)
            o_t = sigmoid(self.Wo @ z_t + self.bo)

            c_cur = f_t * c_cur + i_t * c_that
            h_cur = o_t * np.tanh(c_cur)
            outputs[t] = h_cur
        return outputs, h_cur, c_cur
