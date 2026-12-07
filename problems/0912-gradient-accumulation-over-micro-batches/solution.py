import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    optimizer.zero_grad()
    n = len(micro_batches)
    total = 0
    for x, y in micro_batches:
        outputs = model(x)
        loss = criterion(outputs, y)
        total += loss.item()
        loss /= n
        loss.backward()
    optimizer.step()
    return total/n