def early_stopping(val_losses: list[float], patience: int = 5, min_delta: float = 0.0) -> list[bool]:
    """
    Determine at each epoch whether training should stop based on validation loss.
    
    Args:
        val_losses: List of validation losses at each epoch
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in validation loss to qualify as improvement
    
    Returns:
        List of booleans indicating whether to stop at each epoch
    """
    # Your code here
    ans = []
    bestloss = float('inf')
    e = 0
    for i in range (len(val_losses)):
        if val_losses[i] < bestloss - min_delta:
            bestloss = val_losses[i]
            e = 0
        else:
            e += 1
        ans.append(e >= patience)
    return ans