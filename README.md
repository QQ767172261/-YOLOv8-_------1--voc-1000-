![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe56ec7ef7784f249a662c175133cbdb.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da29781970484f2e91ebbf71bc609cc5.png)
塌方/山体滑坡识别
数据集包含1类别
收集整理好的数据带标注1000张
包含voc格式数据，转换好的yolo格式数据![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2a192ecc968f4f0cadff1b238d86646f.png)
如何使用YOLOv8进行塌方/山体滑坡识别的数据集训练。使用YOLOv8的目标检测功能来进行训练。

### 使用 YOLOv8 训练塌方/山体滑坡识别

#### 数据集信息
- **类别**: 1类 (landslide)
- **图片数量**: 共1000张
- **标注格式**: 
  - VOC 格式 (xml)
  - YOLO 格式 (txt)
- **分辨率**: 假设为统一的分辨率（例如 640x640）

#### 步骤概述
1. **数据集准备**
2. **创建数据集配置文件 (`data.yaml`)**
3. **分割数据集**
4. **训练模型**
5. **评估模型**
6. **可视化训练结果**
7. **清理临时文件**
8. **推理和显示结果**

#### 详细步骤

##### 1. 数据集准备
确保你的数据集已经按照上述格式准备好，并且包含 `images` 和 `labels` 目录。

```
landslide_detection/
├── datasets/
│   └── landslide_dataset/
│       ├── images/
│       │   ├── image1.jpg
│       │   ├── image2.jpg
│       │   └── ...
│       └── labels/
│           ├── image1.txt
│           ├── image2.txt
│           └── ...
└── main.py
```

##### 2. 创建数据集配置文件 (`data.yaml`)
创建一个 `data.yaml` 文件来配置数据集路径和类别信息。

```yaml
train: ./datasets/landslide_dataset/train/images
val: ./datasets/landslide_dataset/val/images

nc: 1  # 类别数量
names: ['landslide']
```

##### 3. 分割数据集
将数据集分割成训练集和验证集。

```python
import os
import random
from pathlib import Path
import shutil

def split_dataset(data_dir, train_ratio=0.8):
    images = list(Path(data_dir).glob('*.jpg'))
    random.shuffle(images)
    
    num_train = int(len(images) * train_ratio)
    train_images = images[:num_train]
    val_images = images[num_train:]
    
    train_dir = Path(data_dir).parent / 'train'
    val_dir = Path(data_dir).parent / 'val'
    
    train_img_dir = train_dir / 'images'
    train_label_dir = train_dir / 'labels'
    val_img_dir = val_dir / 'images'
    val_label_dir = val_dir / 'labels'
    
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_label_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    val_label_dir.mkdir(parents=True, exist_ok=True)
    
    for img in train_images:
        label_path = img.with_suffix('.txt')
        shutil.copy(img, train_img_dir / img.name)
        shutil.copy(label_path, train_label_dir / label_path.name)
    
    for img in val_images:
        label_path = img.with_suffix('.txt')
        shutil.copy(img, val_img_dir / img.name)
        shutil.copy(label_path, val_label_dir / label_path.name)

# 使用示例
split_dataset('./datasets/landslide_dataset/images')
```

##### 4. 训练模型
使用YOLOv8进行目标检测训练。

```python
import torch
from ultralytics import YOLO

# 设置随机种子以保证可重复性
torch.manual_seed(42)

# 定义数据集路径
dataset_config = 'data.yaml'

# 加载预训练的YOLOv8n模型
model = YOLO('yolov8n.pt')

# 训练模型
results = model.train(
    data=dataset_config,
    epochs=100,
    imgsz=640,
    batch=16,
    name='landslide_detection',
    project='runs/detect'
)

# 评估模型
metrics = model.val()

# 保存最佳模型权重
best_model_weights = 'runs/detect/landslide_detection/weights/best.pt'
print(f"Best model weights saved to {best_model_weights}")
```

##### 5. 可视化训练结果
可视化训练结果。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/landslide_detection/weights/best.pt')

# 可视化训练结果
model.plot_results(save=True, save_dir='runs/detect/landslide_detection')
```

##### 6. 清理临时文件
清理不必要的临时文件。

```python
import shutil

def clean_temp_files(project_dir):
    temp_dirs = [
        f'{project_dir}/wandb',
        f'{project_dir}/cache'
    ]
    
    for dir_path in temp_dirs:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
            print(f"Removed directory: {dir_path}")

# 使用示例
clean_temp_files('runs/detect/landslide_detection')
```

##### 7. 推理和显示结果
推理和显示结果。

```python
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 7.1 检测单张图片
def detect_image(model, image_path, conf_threshold=0.5):
    results = model.predict(image_path, conf=conf_threshold)[0]
    annotated_frame = annotate_image(image_path, results, model)
    return annotated_frame

def annotate_image(image_path, results, model):
    frame = cv2.imread(image_path)
    for result in results.boxes.cpu().numpy():
        r = result.xyxy[0].astype(int)
        cls = int(result.cls[0])
        conf = result.conf[0]
        
        label = f"{model.names[cls]} {conf:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
        cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return frame

# 主函数
def main():
    # 加载模型
    model = YOLO('runs/detect/landslide_detection/weights/best.pt')
    
    # 动态调整置信度阈值
    conf_threshold = 0.5
    
    # 测试图片路径
    test_image_path = './datasets/landslide_dataset/images/test_image.jpg'
    annotated_image = detect_image(model, test_image_path, conf_threshold)
    cv2.imwrite('annotated_test_image.jpg', annotated_image)
    plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
    
    # 统计检测到的物体数量
    results = model.predict(test_image_path, conf=conf_threshold)[0]
    class_counts = {}
    for result in results.boxes.cpu().numpy():
        cls = int(result.cls[0])
        class_name = model.names[cls]
        if class_name in class_counts:
            class_counts[class_name] += 1
        else:
            class_counts[class_name] = 1
    
    print("Detection Summary:")
    for class_name, count in class_counts.items():
        print(f"{class_name}: {count}")

if __name__ == "__main__":
    main()
```

#### 运行脚本
在终端中运行以下命令来执行整个流程：

```bash
python main.py
```

### 总结

以上文档包含了从数据集准备、模型训练、评估、可视化训练结果、清理临时文件到推理和显示结果的所有步骤。希望这些详细的信息和代码能够帮助你顺利实施和优化你的塌方/山体滑坡识别系统。



这段代码涵盖了从数据集准备、模型训练、评估、可视化训练结果、清理临时文件到推理和显示结果的所有步骤。你可以根据需要调整参数和路径。
