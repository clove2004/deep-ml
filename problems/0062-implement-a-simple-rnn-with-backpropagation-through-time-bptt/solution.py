
import numpy as np
class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the RNN with random weights and zero biases.
        """
        self.hidden_size = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size)*0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size)*0.01
        self.W_hy = np.random.randn(output_size, hidden_size)*0.01
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))
        self.cache = None

    def forward(self, x):
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        T = x.shape[0]
        output_size = self.b_y.shape[0]
        y = np.zeros((T, output_size, 1), dtype=float)

        h_prev = np.zeros((self.hidden_size, 1), dtype=float)
        xs = []
        hs = [h_prev]

        for t in range(T):
            x_t = x[t].reshape(-1, 1)
            h_t = np.tanh(self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h)
            y_t = self.W_hy @ h_t + self.b_y

            y[t] = y_t
            xs.append(x_t)
            hs.append(h_t)
            h_prev = h_t

        self.cache = (xs, hs, y)
        return y

    def backward(self, x, y, learning_rate):
        """
        Backpropagation through time to adjust weights based on error gradient.
        """
        T = x.shape[0]

        if self.cache is not None and len(self.cache[1]) == T + 1:
            xs, hs, y_hats = self.cache
        else:
            h_prev = np.zeros((self.hidden_size, 1), dtype=float)
            xs = []
            hs = [h_prev]
            y_hats = np.zeros((T, self.b_y.shape[0], 1), dtype=float)
            for t in range(T):
                x_t = x[t].reshape(-1, 1)
                h_t = np.tanh(self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h)
                y_hats[t] = self.W_hy @ h_t + self.b_y
                xs.append(x_t)
                hs.append(h_t)
                h_prev = h_t
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((self.hidden_size, 1), dtype=float)
        for t in reversed(range(T)):
            y_t = y[t].reshape(-1, 1)

            dy_hat = y_hats[t] - y_t # dL / dy_hat_t
            dW_hy += dy_hat @ hs[t + 1].T
            db_y += dy_hat

            # Tổng gradient truyền về h_t: từ output bước t + từ hidden bước t+1
            dh = self.W_hy.T @ dy_hat + dh_next

            # Qua hàm kích hoạt tanh: dz_t = dh_t * (1 - h_t^2)
            dz = dh * (1.0 - hs[t + 1] ** 2)

            # Đóng góp vào W_xh, W_hh, b_h
            dW_xh += dz @ xs[t].T
            dW_hh += dz @ hs[t].T
            db_h += dz

            # Truyền gradient ngược về h_{t-1}
            dh_next = self.W_hh.T @ dz
        self.W_xh -= learning_rate * dW_xh
        self.W_hh -= learning_rate * dW_hh
        self.W_hy -= learning_rate * dW_hy
        self.b_h -= learning_rate * db_h
        self.b_y -= learning_rate * db_y
