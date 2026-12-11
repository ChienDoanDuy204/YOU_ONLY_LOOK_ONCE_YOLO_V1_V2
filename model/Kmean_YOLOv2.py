import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.ops import box_iou


class Kmean(nn.Module):
    """K-Means clustering for YOLOv2 anchor boxes using 1 - IoU distance."""

    def __init__(self, num_anchors: int = 5, max_iterators: int = 100) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.max_iterators = max_iterators

    def IOU(self, boxA: torch.Tensor, boxB: torch.Tensor) -> torch.Tensor:
        """Compute pairwise centered IoU between (K, 2) centroids and (N, 2) GT boxes."""
        centroi = boxA.clone().repeat(1, 2)
        mask = torch.tensor(
            [[-0.5, -0.5, 0.5, 0.5]],
            device=boxA.device,
            dtype=boxA.dtype,
        )
        centroi = centroi * mask + 448.0

        BoxGT = boxB.clone().repeat(1, 2)
        BoxGT = BoxGT * mask + 448.0

        return box_iou(centroi, BoxGT)

    def _extract_wh_from_dataloader(self, dataloader: DataLoader) -> torch.Tensor:
        """Extract valid (w, h) bounding box dimensions from a letterboxed DataLoader."""
        wh_list: list[torch.Tensor] = []
        for _, target_padded, mask_gt_boxes in dataloader:
            valid_mask = (
                mask_gt_boxes.bool()
                & (target_padded[..., 2] > 0)
                & (target_padded[..., 3] > 0)
            )
            valid_wh = target_padded[valid_mask][:, 2:4].detach().cpu().float()
            if valid_wh.numel() > 0:
                wh_list.append(valid_wh)

        if not wh_list:
            raise ValueError("No valid bounding boxes found in dataloader.")

        boxes_wh = torch.cat(wh_list, dim=0)
        if len(boxes_wh) < self.num_anchors:
            raise ValueError(
                f"Need at least {self.num_anchors} boxes for K-Means, got {len(boxes_wh)}."
            )
        return boxes_wh

    def forward(self, data: DataLoader | torch.Tensor) -> torch.Tensor:
        """Run K-Means clustering on (W, H) boxes from a DataLoader or (N, 2) tensor."""
        if isinstance(data, DataLoader):
            dataset = self._extract_wh_from_dataloader(data)
        elif isinstance(data, torch.Tensor):
            dataset = data.float()
            if dataset.ndim != 2 or dataset.shape[1] != 2:
                raise ValueError(f"Expected tensor shape (N, 2), got {tuple(dataset.shape)}")
            if len(dataset) < self.num_anchors:
                raise ValueError(
                    f"Need at least {self.num_anchors} boxes for K-Means, got {len(dataset)}."
                )
        else:
            raise TypeError(
                f"Expected DataLoader or torch.Tensor, got {type(data).__name__}"
            )

        index = torch.randperm(len(dataset), device=dataset.device)[:self.num_anchors]
        centroi = dataset[index]

        for _ in range(1, self.max_iterators + 1):
            iou = self.IOU(centroi, dataset)
            distance = 1 - iou

            # 1. Gán mỗi box vào cụm có khoảng cách nhỏ nhất (IoU lớn nhất)
            if distance.shape[0] == self.num_anchors:
                nearest_clusters = torch.argmin(distance, dim=0)
            else:
                nearest_clusters = torch.argmin(distance, dim=1)

            # 2. Cập nhật lại tâm centroid bằng trung bình cộng các box trong cụm
            new_centroi = torch.zeros_like(centroi)
            for k in range(self.num_anchors):
                assigned_points = dataset[nearest_clusters == k]
                if len(assigned_points) > 0:
                    new_centroi[k] = assigned_points.mean(dim=0)
                else:
                    new_centroi[k] = centroi[k]

            # 3. Kiểm tra điều kiện hội tụ (nếu tâm không đổi thì dừng sớm)
            if torch.allclose(centroi, new_centroi, atol=1e-4):
                break

            centroi = new_centroi

        # Sắp xếp các anchor boxes theo diện tích tăng dần (w * h)
        areas = centroi[:, 0] * centroi[:, 1]
        centroi = centroi[torch.argsort(areas)]

        return centroi