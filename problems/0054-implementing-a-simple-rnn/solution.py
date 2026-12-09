import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    # Your code here
    hidden_state = initial_hidden_state
    T = len(input_sequence)
    input_sequence = np.asarray(input_sequence, dtype=float)
    b = np.asarray(b, dtype=float)
    Wx = np.asarray(Wx, dtype=float)
    Wh = np.asarray(Wh, dtype=float)
    for t in range (T):
        hidden_state = np.tanh(Wx@input_sequence[t] + Wh@hidden_state + b)
    return np.round(hidden_state, 4).tolist()