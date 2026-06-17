import torch
import torch.nn as nn


class JointQuantileLoss(nn.Module):
    def __init__(self, quantiles, scale_quantile, threshold=None, extreme_threshold=None,
                 scaling_factor=None, scaling_factor_extreme=None):
        super(JointQuantileLoss, self).__init__()
        self.quantiles = quantiles
        self.scale_quantile = scale_quantile
        self.threshold = threshold
        self.extreme_threshold = extreme_threshold
        self.scaling_factor = scaling_factor
        self.scaling_factor_extreme = scaling_factor_extreme
        self.median_index = quantiles.index(0.5)
        self.lower_indices = [i for i,q in enumerate(quantiles) if q<0.5]
        self.upper_indices = [i for i,q in enumerate(quantiles) if q>0.5]
    def quantile_loss(self, y_true, y_pred, tau):
        e = y_true - y_pred
        return torch.max(tau*e, (tau-1)*e)
    def forward(self, predictions, targets):
        targets = targets.squeeze(-1)
        median_pred = predictions[:, self.median_index]
        if self.threshold is not None:
            w = torch.ones_like(targets)
            above = targets > self.threshold
            w[above] = torch.clamp(self.scaling_factor*(targets[above] - self.threshold), min=1)
            if self.extreme_threshold is not None:
                ext = targets > self.extreme_threshold
                w[ext] = w[ext] * self.scaling_factor_extreme
            mse_loss = torch.mean(w*(median_pred-targets)**2)
        else:
            mse_loss = torch.mean((median_pred-targets)**2)
        loss = mse_loss
        for i,q in enumerate(self.quantiles):
            if i==self.median_index: continue
            loss += self.scale_quantile[i]*torch.mean(self.quantile_loss(targets,predictions[:,i],q))
        return loss



# # USED IN BO IN OUTDATED SCRIPT
# class JointQuantileLoss(nn.Module):
#     def __init__(self, quantiles, scale_quantile, threshold=None, extreme_threshold=None,
#                  scaling_factor=None, scaling_factor_extreme=None):
#         super().__init__()
#         self.quantiles = quantiles
#         self.scale_quantile = scale_quantile
#         self.threshold = threshold
#         self.extreme_threshold = extreme_threshold
#         self.scaling_factor = scaling_factor
#         self.scaling_factor_extreme = scaling_factor_extreme
#         self.median_index = quantiles.index(0.5)

#     def quantile_loss(self, y_true, y_pred, tau):
#         e = y_true - y_pred
#         return torch.max(tau * e, (tau - 1) * e)

#     def forward(self, predictions, targets):
#         targets = targets.squeeze(-1)
#         median_pred = predictions[:, self.median_index]
#         # weighted MSE for median
#         if self.threshold is not None:
#             w = torch.ones_like(targets)
#             above = targets > self.threshold
#             w[above] = torch.clamp(self.scaling_factor * (targets[above] - self.threshold), min=1)
#             if self.extreme_threshold is not None:
#                 ext = targets > self.extreme_threshold
#                 w[ext] *= self.scaling_factor_extreme
#             mse = torch.mean(w * (median_pred - targets) ** 2)
#         else:
#             mse = torch.mean((median_pred - targets) ** 2)
#         loss = mse
#         # add quantile losses
#         for i, q in enumerate(self.quantiles):
#             if i == self.median_index:
#                 continue
#             loss += self.scale_quantile[i] * torch.mean(self.quantile_loss(targets, predictions[:, i], q))
        
#         return loss