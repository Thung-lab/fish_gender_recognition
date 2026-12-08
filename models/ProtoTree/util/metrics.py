import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def metrics_calc(y_pred, y_true, num_classes):
    """
    Computes accuracy, precision, recall, and F1-score.
    
    Args:
        y_pred (torch.Tensor): Predicted labels.
        y_true (torch.Tensor): Ground truth labels.
        num_classes (int): Number of classes.
    
    Returns:
        tuple: (accuracy, overall_precision, overall_recall, f1_scores, overall_f1)
    """
    y_pred = y_pred.numpy() if isinstance(y_pred, torch.Tensor) else y_pred
    y_true = y_true.numpy() if isinstance(y_true, torch.Tensor) else y_true
    
    # Compute accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Compute precision, recall, and F1-score for each class
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_scores = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Compute overall precision, recall, and F1-score (macro average)
    overall_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    overall_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    overall_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    return accuracy, overall_precision, overall_recall, f1_scores, overall_f1

# Example usage:
# accuracy, overall_precision, overall_recall, f1_scores, overall_f1 = metrics_calc(y_pred.cpu(), y_true.cpu(), tree._num_classes)
