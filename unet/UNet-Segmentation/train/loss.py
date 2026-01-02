import torch
from torch import Tensor


class Loss():
    def __init__(
            self,
            num_classes: int,
            method: str,
            threshold: float = 0.5,
            epsilon: float = 1e-6,
    ) -> None:
        """
        Args:
            num_classes (int): The number of classes
            method (str): The method to compute the coefficient ('dice' or 'iou')
            threshold (float): The threshold value (default: 0.5)
            epsilon (float): The epsilon value (default: 1e-6)
        """

        # Attributes
        self.num_classes = num_classes
        self.method = method
        self.threshold = threshold
        self.epsilon = epsilon
        self.activation = torch.sigmoid if num_classes == 1 else lambda x: torch.softmax(x, dim=1)

    def get_coefficient(self, preds: Tensor, masks: Tensor) -> Tensor:
        """
        Args:
        preds (Tensor): The predicted outputs
        masks (Tensor): The ground truth masks
        """

        preds = self.activation(preds)

    # 如果 preds 已经是单通道 [B,1,H,W]，则只计算一次，不再循环
        if preds.shape[1] == 1:
            pred_c = preds.view(-1)
            mask_c = masks.view(-1)

            pred_bin = (pred_c > self.threshold)
            mask_bin = (mask_c > self.threshold)

            tp = (pred_bin & mask_bin).sum().float()
            pred_sum = pred_bin.sum().float()
            mask_sum = mask_bin.sum().float()

            if self.method == 'iou':
                union = pred_sum + mask_sum - tp
                coef = (tp + self.epsilon) / (union + self.epsilon)
            elif self.method == 'dice':
                denom = pred_sum + mask_sum
                coef = (2 * tp + self.epsilon) / (denom + self.epsilon)
            else:
                raise ValueError(f"Unknown method '{self.method}', choose 'dice' or 'iou'.")

            return coef

    # 否则（多通道）继续原逻辑
        coefs = []
        for c in range(self.num_classes):
            pred_c = preds[:, c].view(-1)
            if self.num_classes > 1:
                mask_c = (masks == c).float().view(-1)
            else:
                mask_c = masks.view(-1)

            pred_bin = (pred_c > self.threshold)
            mask_bin = (mask_c > self.threshold)

            tp = (pred_bin & mask_bin).sum().float()
            pred_sum = pred_bin.sum().float()
            mask_sum = mask_bin.sum().float()

            if self.method == 'iou':
                union = pred_sum + mask_sum - tp
                coef = (tp + self.epsilon) / (union + self.epsilon)
            elif self.method == 'dice':
                denom = pred_sum + mask_sum
                coef = (2 * tp + self.epsilon) / (denom + self.epsilon)
            else:
                raise ValueError(f"Unknown method '{self.method}', choose 'dice' or 'iou'.")

            coefs.append(coef)

        return torch.stack(coefs).mean()

    
    def get_loss(self, preds: Tensor, masks: Tensor) -> Tensor:
        """
        Args:
            preds (Tensor): The predicted outputs
            masks (Tensor): The ground truth masks
        """

        # Get coefficient
        coef = self.get_coefficient(preds, masks)

        # Compute loss
        return 1.0 - coef

