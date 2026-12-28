from unittest.mock import patch

import cv2
import numpy as np
from ultralytics.data.augment import RandomPerspective
from ultralytics.data.dataset import YOLODataset


class RGBIRDataset(YOLODataset):
    def load_image(self, i, rect_mode=True):
        bgr, original_shape, shape = super().load_image(i, rect_mode)
        ir_path = self.im_files[i].replace("visible", "infrared")
        ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        if ir.shape != shape:
            ir = cv2.resize(ir, shape[::-1], interpolation=cv2.INTER_LINEAR)
        return np.dstack((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ir)), original_shape, shape


class IRPerspective(RandomPerspective):
    def affine_transform(self, img, border):
        img, matrix, scale = super().affine_transform(np.dstack((img, img[..., :1])), border)
        return np.repeat(img[..., 3:], 3, axis=2), matrix, scale


class IRDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        with patch("ultralytics.data.augment.RandomPerspective", IRPerspective):
            return super().build_transforms(hyp)


DATASETS = {"pair": RGBIRDataset, "rgb": YOLODataset, "ir": IRDataset}


def build_dataset(img_path, args, data, modality, train, batch, rect):
    data["channels"] = 4 if modality == "pair" else 3
    if modality == "ir":
        img_path = img_path.replace("visible", "infrared")
    return DATASETS[modality](
        img_path=img_path,
        imgsz=args.imgsz,
        batch_size=batch,
        augment=train,
        hyp=args,
        rect=rect or not train,
        stride=32,
        pad=0.0 if train or rect else 0.5,
        prefix="train: " if train else "val: ",
        data=data,
    )
