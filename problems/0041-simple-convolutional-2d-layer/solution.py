import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape
    
    # Your code here
    padded_matrix = np.pad(input_matrix, pad_width=padding, mode="constant", constant_values=0)
    h_out = ((input_height + 2*padding - kernel_height)//stride) + 1
    w_out = ((input_width + 2*padding - kernel_width)//stride) + 1
    output_matrix = np.zeros((h_out, w_out), dtype=float)
    for i in range (h_out):
        for j in range (w_out):
            start_h = i*stride
            end_h = start_h + kernel_height
            start_w = j*stride
            end_w = start_w + kernel_width
            output_matrix[i][j] = np.sum(padded_matrix[start_h:end_h, start_w:end_w] * kernel)
    return output_matrix
