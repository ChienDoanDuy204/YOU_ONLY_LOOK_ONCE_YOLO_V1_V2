from pathlib import Path
from torchvision.datasets import VOCDetection
import os

if __name__ == '__main__':
    root = Path(__file__).parent.parent.parent
    data_dir_voc2012 = str(root / 'data'/'voc2012')
    train_dir_2012 = str(root/'data'/'voc2012'/'train')
    val_dir_2012 = str(root/'data'/'voc2012'/'val')
    data_dir_voc2007 = str(root / 'data'/'voc2007')
    train_dir_2007 = str(root/'data'/'voc2007'/'train')
    val_dir_2007 = str(root/'data'/'voc2007'/'val')
    os.makedirs(data_dir_voc2012, exist_ok=True)
    os.makedirs(train_dir_2012, exist_ok=True)
    os.makedirs(val_dir_2012, exist_ok=True)
    os.makedirs(data_dir_voc2007, exist_ok=True)
    os.makedirs(train_dir_2007, exist_ok=True)
    os.makedirs(val_dir_2007, exist_ok=True)
    voc_train_12 = VOCDetection(root=train_dir_2012, year="2012", image_set="train", download=True)
    voc_val_12 = VOCDetection(root=val_dir_2012, year="2012", image_set="val", download=True)
    voc_train_07 = VOCDetection(root=train_dir_2007, year="2007", image_set="train", download=True)
    voc_val_07 = VOCDetection(root=val_dir_2007, year="2007", image_set="val", download=True)