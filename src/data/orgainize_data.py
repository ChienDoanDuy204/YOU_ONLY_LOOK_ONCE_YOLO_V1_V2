from pathlib import Path
from torchvision.datasets import VOCDetection
from torchvision.transforms import transforms
from torch.utils.data import ConcatDataset
from torch.utils.data import Dataset
import torch.nn as nn
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
VOC_CLASSES: list[str] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
CLASS2INDEX: dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(VOC_CLASSES)}


class VOCdataset(Dataset):
    """Pascal VOC Dataset wrapper with optional transforms and class-to-index mapping.

    Parameters:
    -----------
    data_dir : str | None, default=None
        Root directory where VOCdevkit is stored (e.g. data/train or data/val).
    image_set : str, default='train'
        Dataset split to load ('train', 'val', or 'trainval').
    year : str, default='2012'
        Dataset release year ('2007' or '2012').
    list_transformation : list, default=[]
        List of additional torchvision transforms to apply after ToTensor() (e.g. Normalize).
    class2idx : dict | None, default=None
        Mapping dictionary from class name string to integer index [0..19].
        Defaults to standard VOC CLASS2INDEX if None.
    """

    def __init__(
        self,
        data_dir: str | None = None,
        image_set: str = "train",
        year: str = "all",
        class2idx: dict[str, int] | None = None,
    ) -> None:
        if image_set == 'train':
            data_dir_07 = data_dir/'voc2007'/'train'
            data_dir_12 = data_dir/'voc2012'/'train'
        elif image_set == 'val':
            data_dir_07 = data_dir/'voc2007'/'val'
            data_dir_12 = data_dir/'voc2012'/'val'
        if year =='all':
            voc2012 = VOCDetection(root=str(data_dir_12),year='2012',image_set=image_set,download=True)
            voc2007 = VOCDetection(root=str(data_dir_07),year='2007',image_set=image_set,download=True)
            self.voc = ConcatDataset([voc2012, voc2007])
        elif year =='2007':
            self.voc = VOCDetection(root=str(data_dir_07),year='2007',image_set=image_set,download=True)
        elif year =='2012':
            self.voc = VOCDetection(root=str(data_dir_12),year='2012',image_set=image_set,download=True)
        self.class2idx = CLASS2INDEX if class2idx is None else class2idx
    def __len__(self) -> int:
        """Return the total number of images in this dataset split."""
        return len(self.voc)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Retrieve image tensor and bounding box target dictionary at given index.

        Parameters:
        -----------
        index : int
            Dataset index of the sample to retrieve.

        Returns:
        --------
        tuple[torch.Tensor, dict[str, torch.Tensor]]
            - img: Image tensor of shape (3, H, W)
            - target: Dict containing:
                - 'boxes': FloatTensor of shape (num_objects, 4) in [cx, cy, w, h] format.
                - 'labels': FloatTensor of shape (num_objects,) containing class indices.
        """
        img, target = self.voc[index]
        boxes = []
        labels = []
        objects = target["annotation"].get("object", [])
        if isinstance(objects, dict):
            objects = [objects]

        for obj in objects:
            if self.class2idx is not None and obj["name"] in self.class2idx:
                labels.append(self.class2idx[obj["name"]])
            else:
                labels.append(obj["name"])
            x1 = float(obj["bndbox"]["xmin"])
            y1 = float(obj["bndbox"]["ymin"])
            x2 = float(obj["bndbox"]["xmax"])
            y2 = float(obj["bndbox"]["ymax"])
            boxes.append([x1 + (x2 - x1) / 2.0, y1 + (y2 - y1) / 2.0, x2 - x1, y2 - y1])

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.float32)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.float32)

        return img, {"boxes": boxes_tensor, "labels": labels_tensor}

def build_transforms(augment: bool, size = 416):
    aug = []
    if augment:
        aug = [
            A.Rotate(angle_range=(-30, 30), p = 0.3),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(p = 0.3, brightness_range=(0.8,1.2), contrast_range=(0.8,1.2), saturation_range=(0.8,1.2), hue_range=(-0.1,0.1)),
            A.GaussNoise(per_channel=True, p=0.3),
            A.ChannelShuffle(p = 0.3),
            A.RandomSizedCrop(
                min_max_height=[300, 500],
                size=(416,416),
                p = 0.5,
            ),
        ]

        # Kỹ thuật letterbox
    letterbox = [
        A.LongestMaxSize(max_size=416),
        A.PadIfNeeded(
            size,
            size,
            border_mode=cv2.BORDER_CONSTANT,
            position='center',
        )
    ]
    return A.Compose(
        transforms= aug + letterbox + [A.Normalize(mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)), A.ToTensorV2()],
        bbox_params=A.BboxParams(
            coord_format = 'cxcywh',
            label_fields = ['labels',],
            min_visibility = 0.3,
        )
    )

def collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]], augment: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-sized images and bounding boxes in a batch to uniform dimensions.

    Parameters:
    -----------
    batch : list[tuple[torch.Tensor, dict[str, torch.Tensor]]]
        List of (img, target) tuples returned by VOCdataset.__getitem__.

    Returns:
    --------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        - img_padded: Tensor of shape (B, 3, H_max, W_max) with images placed at top-left.
        - target_padded: Tensor of shape (B, M_max, 5) with [cx, cy, w, h, label].
        - mask_gt_boxes: Boolean tensor of shape (B, M_max) indicating valid ground truth boxes.
    """
    imgs, targets = zip(*batch)
    batch_size = len(imgs)
    ### Data augumentation
    transform = build_transforms(augment = augment)
    imgs_augumented = ()
    targets_augumented = ()
    for img, target in zip(imgs, targets):
        transformed = transform(
            image = np.array(img.convert('RGB')),
            bboxes = target['boxes'].detach().cpu().tolist(),
            labels = target['labels'].detach().cpu().tolist()
        )
        transformed_img = transformed['image']
        transformed_bboxes = torch.tensor(transformed['bboxes'])
        transformed_labels = torch.tensor(transformed['labels'])
        imgs_augumented += (transformed_img,)
        targets_augumented += ({"boxes": transformed_bboxes, "labels": transformed_labels},)
    imgs = torch.stack(imgs_augumented, dim = 0)
    targets = targets_augumented

    num_gt_boxes_max = max(len(tgt["boxes"]) for tgt in targets)
    num_gt_boxes_max = max(1, num_gt_boxes_max)

    target_padded = torch.zeros((len(imgs), num_gt_boxes_max, 5), dtype=torch.float32)
    mask_gt_boxes = torch.zeros((len(imgs), num_gt_boxes_max), dtype=torch.bool)

    # padding cho boxes và labels
    for k, target in enumerate(targets):
        num_gt = len(target["boxes"])
        if num_gt > 0:
            target_padded[k, :num_gt, :4] = target["boxes"]
            target_padded[k, :num_gt, 4] = target["labels"]
            mask_gt_boxes[k, :num_gt] = True
    return imgs, target_padded, mask_gt_boxes
