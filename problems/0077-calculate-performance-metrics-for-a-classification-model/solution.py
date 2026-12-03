
def performance_metrics(actual: list[int], predicted: list[int]) -> tuple:
    # Implement your code here
    TP, FN, FP, TN = 0, 0, 0, 0
    n = len(actual)
    for i in range (n):
        if predicted[i] == 1 and actual[i] == 1:
            TP += 1
        elif predicted[i] == 0 and actual[i] == 0:
            TN += 1
        elif predicted[i] == 1 and actual[i] == 0:
            FP += 1
        else:
            FN += 1
    accuracy = (TP + TN)/n 
    precision = TP/(TP + FP)
    recall = TP/(TP + FN)
    f1 = 2*precision*recall/(precision + recall)
    specificity = TN/(TN + FP)
    negativePredictive = TN/(TN + FN)
    confusion_matrix = [[TP, FN], [FP, TN]]
    return confusion_matrix, round(accuracy, 3), round(f1, 3), round(specificity, 3), round(negativePredictive, 3)
