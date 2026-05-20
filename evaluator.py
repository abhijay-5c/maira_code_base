import numpy as np
import torch
import logging
import sys
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_recall_curve,
)
from sklearn.utils.multiclass import unique_labels
import json
import os
import pandas as pd

logger = logging.getLogger(__name__)

class Evaluator:
    """Evaluator for binary chest X-ray classification."""
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object containing evaluation settings
        """
        self.config = config
        self.class_names = ['Normal', 'Abnormal']
    
    def compute_metrics(self, predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            
        Returns:
            Dictionary containing accuracy, precision, recall, and f1 score
        """
        # Calculate basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, average='weighted')
        recall = recall_score(labels, predictions, average='weighted')
        f1 = f1_score(labels, predictions, average='weighted')
        
        # Calculate per-class metrics
        precision_per_class = precision_score(labels, predictions, average=None)
        recall_per_class = recall_score(labels, predictions, average=None)
        f1_per_class = f1_score(labels, predictions, average=None)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'precision_normal': precision_per_class[0],
            'precision_abnormal': precision_per_class[1],
            'recall_normal': recall_per_class[0],
            'recall_abnormal': recall_per_class[1],
            'f1_normal': f1_per_class[0],
            'f1_abnormal': f1_per_class[1]
        }
        
        return metrics
    
    def compute_detailed_metrics(self, predictions: np.ndarray, labels: np.ndarray, 
                               probabilities: Optional[np.ndarray] = None) -> Dict:
        """
        Compute detailed classification metrics including confusion matrix and ROC.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            probabilities: Predicted probabilities (for ROC analysis)
            
        Returns:
            Dictionary containing detailed metrics
        """
        # Basic metrics
        basic_metrics = self.compute_metrics(predictions, labels)
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Classification report
        report = classification_report(labels, predictions, 
                                     target_names=self.class_names, 
                                     output_dict=True)
        
        detailed_metrics = {
            'basic_metrics': basic_metrics,
            'confusion_matrix': cm,
            'classification_report': report,
        }
        
        # ROC metrics if probabilities are provided
        if probabilities is not None:
            try:
                # For binary classification, use probabilities for positive class
                pos_probs = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities
                
                auc = roc_auc_score(labels, pos_probs)
                fpr, tpr, _ = roc_curve(labels, pos_probs)
                precision_curve, recall_curve, _ = precision_recall_curve(labels, pos_probs)
                
                detailed_metrics.update({
                    'auc': auc,
                    'roc_curve': {'fpr': fpr, 'tpr': tpr},
                    'pr_curve': {'precision': precision_curve, 'recall': recall_curve}
                })
            except Exception as e:
                logger.warning(f"Could not compute ROC metrics: {e}")
        
        return detailed_metrics
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[str] = None) -> None:
        """
        Plot and save confusion matrix.
        
        Args:
            cm: Confusion matrix
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, auc: float,
                      save_path: Optional[str] = None) -> None:
        """
        Plot ROC curve.
        
        Args:
            fpr: False positive rates
            tpr: True positive rates
            auc: Area under the curve
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, precision: np.ndarray, recall: np.ndarray,
                                   save_path: Optional[str] = None) -> None:
        """
        Plot Precision-Recall curve.
        
        Args:
            precision: Precision values
            recall: Recall values
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self, model: torch.nn.Module, data_loader: torch.utils.data.DataLoader,
                      device: torch.device) -> Dict:
        """
        Evaluate model on given data loader.
        
        Args:
            model: The model to evaluate
            data_loader: Data loader for evaluation
            device: Device to run evaluation on
            
        Returns:
            Dictionary containing evaluation results
        """
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_file_paths = []
        
        # Add progress logging
        total_batches = len(data_loader)
        print(f"Starting evaluation on {total_batches} batches...", flush=True)
        logger.info(f"Starting evaluation on {total_batches} batches...")
        
        binary_single = getattr(self.config, 'num_classes', 2) == 1
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                pixel_values = batch['pixel_values'].to(device)
                labels = batch['labels'].to(device)
                # Per-image paths if dataset provides them (DataLoader may return list or tuple)
                paths = batch.get('file_path')
                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        all_file_paths.extend(paths)
                    else:
                        all_file_paths.append(paths)
                
                outputs = model(pixel_values)
                logits = outputs['logits']
                
                if binary_single:
                    # Single logit: sigmoid > 0.5 = abnormal
                    prob_abnormal = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                    predicted = (prob_abnormal > 0.5).astype(np.int64)
                    # For ROC etc., pass [1-p, p] as (N, 2)
                    probs_np = np.column_stack([1 - prob_abnormal, prob_abnormal])
                else:
                    probabilities = torch.softmax(logits, dim=-1)
                    _, predicted = torch.max(logits, 1)
                    predicted = predicted.cpu().numpy()
                    probs_np = probabilities.cpu().numpy()
                
                all_predictions.extend(
                    predicted.cpu().numpy() if torch.is_tensor(predicted) else predicted
                )
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probs_np)
                
                # Print progress every 10 batches or at the end
                if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                    progress_msg = f"Processed {batch_idx + 1}/{total_batches} batches ({((batch_idx + 1)/total_batches)*100:.1f}%)"
                    print(progress_msg, flush=True)
                    logger.info(progress_msg)
        
        print("Evaluation complete, computing metrics...", flush=True)
        logger.info("Evaluation complete, computing metrics...")
        
        # Convert to numpy arrays
        predictions = np.array(all_predictions)
        labels = np.array(all_labels)
        probabilities = np.array(all_probabilities)
        
        # Compute detailed metrics
        detailed_metrics = self.compute_detailed_metrics(predictions, labels, probabilities)
        # Attach per-image data for CSV export (if we have paths)
        if all_file_paths and len(all_file_paths) == len(predictions):
            # probabilities is (N, 2) with [prob_normal, prob_abnormal]
            p0 = probabilities[:, 0].tolist()
            p1 = probabilities[:, 1].tolist() if probabilities.shape[1] > 1 else (1.0 - probabilities[:, 0]).tolist()
            detailed_metrics['per_image'] = {
                'file_path': all_file_paths,
                'true_label': labels.tolist(),
                'predicted': predictions.tolist(),
                'prob_normal': p0,
                'prob_abnormal': p1,
            }
        
        return detailed_metrics
    
    def generate_evaluation_report(self, metrics: Dict, save_dir: str) -> None:
        """
        Generate comprehensive evaluation report with plots.
        
        Args:
            metrics: Dictionary containing evaluation metrics
            save_dir: Directory to save the report
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save basic metrics
        basic_metrics = metrics['basic_metrics']
        report_text = f"""
        Chest X-ray Classification Evaluation Report
        ===========================================
        
        Overall Metrics:
        - Accuracy: {basic_metrics['accuracy']:.4f}
        - Precision: {basic_metrics['precision']:.4f}
        - Recall: {basic_metrics['recall']:.4f}
        - F1 Score: {basic_metrics['f1']:.4f}
        - Specificity (TN rate, recall for Normal): {basic_metrics['recall_normal']:.4f}
        
        Per-Class Metrics:
        Normal Class:
        - Precision: {basic_metrics['precision_normal']:.4f}
        - Recall: {basic_metrics['recall_normal']:.4f}
        - F1 Score: {basic_metrics['f1_normal']:.4f}
        
        Abnormal Class:
        - Precision: {basic_metrics['precision_abnormal']:.4f}
        - Recall: {basic_metrics['recall_abnormal']:.4f}
        - F1 Score: {basic_metrics['f1_abnormal']:.4f}
        """
        
        # Add TP, TN, FP, FN counts from confusion matrix (rows=true, cols=pred; 0=Normal, 1=Abnormal)
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            if cm.shape == (2, 2):
                tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
                report_text += f"""
        Confusion Matrix Counts:
        - True Negative (TN):  {tn}
        - False Positive (FP): {fp}
        - False Negative (FN): {fn}
        - True Positive (TP):  {tp}
        """
        
        if 'auc' in metrics:
            report_text += f"\nROC AUC: {metrics['auc']:.4f}"
        
        # Save report
        with open(os.path.join(save_dir, 'evaluation_report.txt'), 'w') as f:
            f.write(report_text)
        
        # Save per-image predictions and probabilities to CSV
        if 'per_image' in metrics:
            pi = metrics['per_image']
            df = pd.DataFrame({
                'file_path': pi['file_path'],
                'true_label': pi['true_label'],
                'predicted': pi['predicted'],
                'prob_normal': pi['prob_normal'],
                'prob_abnormal': pi['prob_abnormal'],
            })
            csv_path = os.path.join(save_dir, 'predictions_per_image.csv')
            df.to_csv(csv_path, index=False)
            logger.info(f"Per-image predictions saved to {csv_path}")
        
        # Plot confusion matrix
        if 'confusion_matrix' in metrics:
            self.plot_confusion_matrix(
                metrics['confusion_matrix'],
                os.path.join(save_dir, 'confusion_matrix.png')
            )
        
        # Plot ROC curve
        if 'roc_curve' in metrics:
            self.plot_roc_curve(
                metrics['roc_curve']['fpr'],
                metrics['roc_curve']['tpr'],
                metrics['auc'],
                os.path.join(save_dir, 'roc_curve.png')
            )
        
        # Plot PR curve
        if 'pr_curve' in metrics:
            self.plot_precision_recall_curve(
                metrics['pr_curve']['precision'],
                metrics['pr_curve']['recall'],
                os.path.join(save_dir, 'pr_curve.png')
            )
        
        logger.info(f"Evaluation report saved to {save_dir}")
        print(report_text) 