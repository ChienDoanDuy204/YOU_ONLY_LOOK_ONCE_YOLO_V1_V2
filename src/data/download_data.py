from pathlib import Path
from torchvision.datasets import VOCDetection
import os

if __name__ == '__main__':
    root = Path(__file__).parent.parent.parent
    data_dir_voc2012 = str(root / 'data'/'voc2012')
    trainval_dir_2012 = str(root/'data'/'voc2012'/'trainval')
    data_dir_voc2007 = str(root / 'data'/'voc2007')
    trainval_dir_2007 = str(root/'data'/'voc2007'/'trainval')
    test_dir_2007 = str(root/'data'/'voc2007'/'test')
    os.makedirs(data_dir_voc2012, exist_ok=True)
    os.makedirs(trainval_dir_2012, exist_ok=True)
    os.makedirs(data_dir_voc2007, exist_ok=True)
    os.makedirs(trainval_dir_2007, exist_ok=True)
    os.makedirs(test_dir_2007, exist_ok=True)
    voc_train_12 = VOCDetection(root=trainval_dir_2012, year="2012", image_set="train", download=True)
    voc_val_12 = VOCDetection(root=trainval_dir_2012, year="2012", image_set="val", download=True)
    voc_train_07 = VOCDetection(root=trainval_dir_2007, year="2007", image_set="train", download=True)
    voc_val_07 = VOCDetection(root=test_dir_2007, year="2007", image_set="val", download=True)