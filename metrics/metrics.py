import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os



def calculate_topk_accuracy(y_pred, y, k = 5):
    with torch.no_grad():
        batch_size = y.shape[0]
        _, top_pred = y_pred.topk(k, 1)
        top_pred = top_pred.t()
        correct = top_pred.eq(y.view(1, -1).expand_as(top_pred))
        correct_1 = correct[:1].reshape(-1).float().sum(0, keepdim = True)
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim = True)
        acc_1 = correct_1 / batch_size
        acc_k = correct_k / batch_size
    return acc_1, acc_k


def calculate_top1_accuracy(y_pred, y):
    """
    Calculate the top-1 accuracy of predictions.

    Args:
        y_pred (torch.Tensor): The predicted logits or probabilities, shape (N, C) where N is batch size and C is the number of classes.
        y (torch.Tensor): The ground truth labels, shape (N,) where N is the batch size.

    Returns:
        torch.Tensor: The top-1 accuracy as a scalar tensor.
    """
    with torch.no_grad():
        # pdb.set_trace()
        batch_size = y.shape[0]
        _, top_pred = y_pred.topk(1, 1)
        top_pred = top_pred.t()
        correct = top_pred.eq(y.view(1, -1).expand_as(top_pred))
        correct_1 = correct[:1].reshape(-1).float().sum(0, keepdim = True)
        accuracy = correct_1 / batch_size
    return accuracy

def calculate_accuracy(y_pred, y):
    """
    Calculate accuracy of the predictions.

    Args:
        y_pred (torch.Tensor): The predicted logits or probabilities, shape (N, C).
        y (torch.Tensor): The ground truth labels, shape (N,).

    Returns:
        float: The accuracy of the predictions.
    """
    with torch.no_grad():
        # Get the top-1 predictions
        _, predicted = y_pred.max(1)
        # Convert to numpy arrays for sklearn metrics
        y_true_np = y.numpy()
        y_pred_np = predicted.numpy()
        accuracy = accuracy_score(y_true_np, y_pred_np)
    return accuracy

def calculate_precision_recall_f1(y_pred, y, num_classes):
    """
    Calculate precision, recall, and F1 score for each class and overall.

    Args:
        y_pred (torch.Tensor): The predicted logits or probabilities, shape (N, C).
        y (torch.Tensor): The ground truth labels, shape (N,).
        num_classes (int): The number of classes.

    Returns:
        tuple: Precision, recall, and F1 score for each class and overall.
    """
    with torch.no_grad():
        # Get the top-1 predictions
        _, predicted = y_pred.max(1)
        # Convert to numpy arrays for sklearn metrics
        y_true_np = y.numpy()
        y_pred_np = predicted.numpy()
        
        # Calculate precision, recall, and F1 score
        precision = precision_score(y_true_np, y_pred_np, average=None, labels=np.arange(num_classes))
        recall = recall_score(y_true_np, y_pred_np, average=None, labels=np.arange(num_classes))
        f1_scores = f1_score(y_true_np, y_pred_np, average=None, labels=np.arange(num_classes))
        
        # Calculate the overall F1 Score using macro-averaging
        overall_f1 = f1_score(y_true_np, y_pred_np, average='macro')
    
    return precision, recall, f1_scores, overall_f1

def metrics_calc(y_pred, y, num_classes):
    """
    Calculate and print accuracy, precision, recall, and F1 score using Scikit-Learn metrics.

    Args:
        y_pred (torch.Tensor): The predicted logits or probabilities, shape (N, C).
        y (torch.Tensor): The ground truth labels, shape (N,).
        num_classes (int): The number of classes in the classification problem.

    Returns:
        tuple: Accuracy, precision, recall, F1 score for each class, and overall F1 score.
    """
    accuracy = calculate_accuracy(y_pred, y)
    print(f"Accuracy: {accuracy:.4f}")

    precision, recall, f1_scores, overall_f1 = calculate_precision_recall_f1(y_pred, y, num_classes)
    print("Precision per class:", precision)
    print("Recall per class:", recall)
    print("F1 Score per class:", f1_scores)
    print("Overall F1 Score (Macro-Averaged):", overall_f1)

    return accuracy, precision, recall, f1_scores, overall_f1


def record_txt(metrics_results, weights_path, output_file):
    """
    Record precision, recall, F1 scores, and accuracy information to a text file.

    Args:
        metrics (tuple): A tuple containing precision, recall, F1 scores, and overall F1 score.
        weights_path (str): Path to the file containing the model weights and accuracy.
        output_file (str): Path to the output text file where metrics will be recorded.
    """
    accuracy, precision, recall, f1_scores, overall_f1 = metrics_results

    # Load accuracies from the weights file
    weights = torch.load(weights_path)
    valid_acc_best = weights.get('valid_acc_best', 0)
    train_acc = weights.get('train_acc', 0)

    if not os.path.exists(os.path.dirname(output_file)):
        os.makedirs(os.path.dirname(output_file))
    # Open the file for writing
    with open(output_file, 'w') as file:

        # Accuracy
        file.write(f"Acurracy: {accuracy}\n")

        # Record precision, recall, F1 scores
        file.write(f"Precision per class: {precision}\n")
        file.write(f"Recall per class: {recall}\n")
        file.write(f"F1 Score per class: {f1_scores}\n")
        file.write(f"Overall F1 Score (Macro-Averaged): {overall_f1}\n")
        
        # Record accuracy information
        file.write(f"Valid Accuracy (Best): {valid_acc_best * 100:6.2f}%\n")
        file.write(f"Train Accuracy: {train_acc * 100:6.2f}%\n")



# Example usage
if __name__ == "__main__":

    # Sample data with varied predictions
    y_pred = torch.tensor([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1], [0.4, 0.4, 0.2], [0.3, 0.4, 0.3]], dtype=torch.float32)
    y = torch.tensor([2, 0, 1, 2])
    num_classes = 3

    metrics_calc(y_pred, y, num_classes)
