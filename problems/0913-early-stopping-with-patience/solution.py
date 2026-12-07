class EarlyStopping:
    def __init__(self, patience: int, mode: str = 'min'):
        # TODO: store patience, mode, best (initialized to +/-inf), and a bad-step counter
        self.patience = patience
        self.mode = mode 
        self.best = float('inf')
        if self.mode == "max":
            self.best = -self.best
        self.count = 0

    def step(self, metric: float) -> bool:
        # TODO: update best/counter, return True iff should stop
        if self.mode == "min":
            if metric < self.best:
                self.best = metric
                self.count = 0
            else:
                self.count += 1
            return self.count >= self.patience
        else:
            if metric > self.best:
                self.best = metric
                self.count = 0
            else:
                self.count += 1
            return self.count >= self.patience