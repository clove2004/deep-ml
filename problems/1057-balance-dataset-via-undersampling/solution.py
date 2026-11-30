def balance_undersample(data: list) -> list:
    """
    Undersample the majority classes so all classes have the same number of
    samples equal to the minority class count.

    data: list of (sample, label) tuples
    Returns: list of (sample, label) tuples, order-preserving
    """
    if not data:
        return []
    dic = dict()
    mn = 1e10
    for sample, label in data:
        if label not in dic:
            dic[label] = 0
        dic[label] += 1
    for val in dic.values():
        mn = min(mn, val)
    ans = []
    dic.clear()
    for sample, label in data:
        if label not in dic:
            dic[label] = 0
        dic[label] += 1
        if dic[label] <= mn:
            ans.append((sample, label))
    return ans