import torch
import random
import numpy as np
from loguru import logger
from sklearn.metrics import roc_auc_score, precision_recall_curve
import os


class Trainer:
    def __init__(self, model, optimizer, loss_fn,anomaly_score_func_dict, log, loss_weights, epochs, device):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.loss_fn = loss_fn
        self.loss_weights = loss_weights
        self.anomaly_score_func_dict = anomaly_score_func_dict
        self.logger = log
        self.epochs = epochs
        self.device = device

    def train(self, train_loader, val_loader):
        best_auc = 0.0
        for epoch in range(self.epochs):
            logger.info(f"| start epoch:{epoch + 1} train model", enqueue=True)
            loss_dict = {}
            for key in self.loss_fn.keys():
                loss_dict[key] = 0.0

            self.model.train()
            for img, _, _ in train_loader:
                self.optimizer.zero_grad()
                img = img.to(self.device)

                recon = self.model(img)

                total_loss = 0.0
                for i, (loss_name, loss_fn) in enumerate(self.loss_fn.items()):
                    loss = loss_fn(recon, img)
                    total_loss = total_loss + self.loss_weights[i] * loss
                    loss_dict[loss_name] = loss_dict[loss_name] + loss.detach().cpu().numpy()

                total_loss.backward()
                self.optimizer.step()

            for key in loss_dict:
                loss_dict[key] = loss_dict[key] / len(train_loader)

            logger.success(f"| epoch:{epoch + 1} train loss: {total_loss:.4f} |", enqueue=True)
            for key, value in loss_dict.items():
                logger.success(f"| {key} loss: {value:.4f} |", enqueue=True)


            logger.info(f"| Start epoch:{epoch + 1} Testing", enqueue=True)
            evaluation_index = self.validate(val_loader)
            for key, value in evaluation_index.items():
                logger.success(f"| {key}: {value:.2f} |", enqueue=True)
            if best_auc < evaluation_index['auc'] or epoch == self.epochs:
                best_auc = max(best_auc, evaluation_index['auc'])
                model_parameters = {
                    "model_parameters": self.model.state_dict(),
                    "threshold": evaluation_index['threshold']
                }
                self._save_status(model_parameters, f"model_{evaluation_index['auc']}_{epoch + 1}.pth")
            self.model.update_memory()
            self.scheduler.step()
        logger.success(f"| Best AUC: {best_auc:.2f} |", enqueue=True)

    def validate(self, val_loader):
        self.model.eval()

        with torch.no_grad():
            ground_truth_list = []
            anomaly_score_list = []
            for img, labels, _ in val_loader:
                img = img.to(self.device)
                recon = self.model(img)

                ground_truth_list.append(labels.item())
                anomaly_score = 0.0
                for i, (loss_name, loss_fn) in enumerate(self.anomaly_score_func_dict.items()):
                    anomaly_score = anomaly_score + loss_fn(recon, img).cpu().detach().numpy()
                anomaly_score_list.append(anomaly_score)

        precisions, recalls, thresholds = precision_recall_curve(ground_truth_list, anomaly_score_list)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        f1_scores = f1_scores[np.isfinite(f1_scores)]
        max_f1_index = np.argmax(f1_scores)
        max_f1 = f1_scores[max_f1_index]
        best_threshold = thresholds[max_f1_index]
        precision = precisions[max_f1_index]

        anomaly_score = np.where(anomaly_score_list > best_threshold, 1.0, 0.0)
        correct_predictions = (anomaly_score == ground_truth_list)
        accuracy = correct_predictions.mean()

        auc = round(roc_auc_score(ground_truth_list, anomaly_score_list), 3)

        return {
            "auc": auc,
            "accuracy": accuracy,
            "precision": precision,
            "f1": max_f1,
            "threshold": best_threshold
        }

    def _save_status(self, model_dict, name):
        torch.save(model_dict, os.path.join(self.logger.ck_log, name))
        logger.info(f"{name} model saved in{self.logger.ck_log}", enqueue=True)


