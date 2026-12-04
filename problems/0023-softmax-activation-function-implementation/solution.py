import math

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    mxscore = max(scores)
    softmax_l = []
    for score in scores:
        softmax_l.append(math.exp(score - mxscore))
    s = sum(softmax_l)
    for i in range (len(softmax_l)):
        softmax_l[i] /= s 
    return softmax_l
