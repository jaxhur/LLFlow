

检查一下当前代码是否符合我的复现要求

修改代码使其符合我的复现要求，尽量减少大篇幅修改代码

- 根据当前数据集目录修改一下对应的目录、yaml配置文件
- 分开复现LOL-v2-syn、LOL-v2-real 分别训练测试，
- 修改训练代码：使其能够输出剩余时间ETA；周期性输出PSNR和SSIM；周期性的保存训练权重，以便断点续传；执行训练命令时，如果存在权重则自动加载最新的权重而不需要我指定；训练时的验证集使用完整测试集，而不是训练集的部分
- 测试脚本：使其能够保存增强图，输出在三个数据集的PSNR、SSIM、LPIPS的均值、以及模型的Params(M)、TFLOPs(G)评价指标并保存到metric.csv；测试结果统一放到项目根目录的test_result/<数据集名>目录下；
- 图片配对时改为按同名相对路径映射

<img src="img/README_img/framework.png" alt="Framework" style="zoom:67%;" />

# LLFlow原论文
LOLv1：
| Method | PSNR | SSIM | LPIPS |
| :-- | :--: | :--: | :--: |
| LIME | 16.76 | 0.56 | 0.35 |
| RetinexNet | 16.77 | 0.56 | 0.47 |
| DRBN | 20.13 | 0.83 | 0.16 | 
| Kind | 20.87 | 0.80 | 0.17 |
| KinD++ | 21.30 | 0.82 | 0.16 |
| **LLFlow (Ours)** | **25.19** | **0.93 (0.86)** | **0.11** |



# 创建环境

```
git clone https://github.com/jaxhur/LLFlow.git
conda create --name LLFlow python=3.8 -y
conda activate LLFlow
cd LLFlow
pip install -r requirements.txt
pip install -U gdown
apt install -y unzip
```

# 数据集

```
cd ./data
# LOL-v1
gdown "https://drive.google.com/uc?id=1mAN3ll5wWwt1Xz0C7uio31-NJu-50S8Z"
# LOL-v2重命名
gdown "https://drive.google.com/uc?id=1L0UnJg6gZ4Eb7It2EuNxP0L3lQNmKMaP"

unzip LOL-v1.zip -d LOL-v1
unzip LOL-v2-renamed.zip -d LOL-v2

rm LOL-v1.zip LOL-v2-renamed.zip
cd ../
```



```
data/LOL-v1/our485/{low,high}       # 训练
data/LOL-v1/eval15/{low,high}       # 验证、测试

data/LOL-v2/Synthetic/Train/{Low,Normal}
data/LOL-v2/Synthetic/Test/{Low,Normal}

data/LOL-v2/Real_captured/Train/{Low,Normal}
data/LOL-v2/Real_captured/Test/{Low,Normal}
```



# 预训练模型

LOLv1

- 轻量级模型：[Google drive](https://drive.google.com/file/d/1tukKu2KBZ_ohlQiLG4EKnrn1CAt_2F6G/view?usp=sharing)， `./confs/LOL-v1-small.yml`
- 标准大小：[Google drive](https://drive.google.com/file/d/1t3kASTRXbnEnCZ0EcIvGhMHYkoJ8E2C4/view?usp=sharing)， `./confs/LOL-v1.yml`

LOLv2：混合real-syn一起训练😅

- 标准大小：[Google drive](https://drive.google.com/file/d/1n7XwIlNr1lUxgZ9qlmFXCwzMTWSStQIW/view?usp=sharing)，`./confs/LOL-v2-syn.yml`.











# LOLv1

训练

- 4080S
  - 5h
- bs=12
  - 原代码bs=16，会爆显存
- Total epochs: 2460; iters: 150000.
  - Require iter number per epoch: 61
- 项目代码采用GT 均值匹配：`--use_gt_mean_matching`启用原 LLFlow 的遗留亮度匹配，仅用于复现原论文，不作为正式结果。用每张 GT 的灰度均值缩放模型输出。它可能提高指标，但该结果不再是纯低照度图像推理，不能作为严格复现结果。

```
python train.py --opt confs/LOL-v1.yml
# 不推荐使用
python train.py --opt confs/LOL-v1-small.yml --use_gt_mean_matching
```

训练输出

```
experiments/LOL-v1/
-  models
- tb
- training_state
- val_images
train.log
val.log
```

测试

- 🔺需要注意的是原论文采用的是灰度 SSIM😅，会显著高于 RGB SSIM，灰度SSIM为0.9以上，RGB SSIM仍然在0.85左右
- PSNR：21.448
- SSIM：0.85768
- LPIPS：0.114901441335678
- 参数量(M)：38.859481
- FLOPS(G)：286.336745472

```
python test.py --opt confs/LOL-v1.yml --model_path ./experiments/LOL-v1/models/best_psnr_G.pth

# 灰度SSIM
python test.py --opt confs/LOL-v1.yml --model_path ./experiments/LOL-v1/models/best_psnr_G.pth --ssim_mode gray
```

测试输出

```
test_result/LOL-v1/enhanced/
test_result/LOL-v1/per_image_metrics.csv
test_result/LOL-v1/metric.csv
```







# LOLv2-real

训练

- 4080s：6h
- 在约 `5k–6k iter` 数值竟然崩溃了，`nll:nan` 表明 flow 的负对数似然已变成非有限值；验证长期固定在 `PSNR=8.0784、SSIM=0.0018`，是 NaN 输出经图像转换后退化成近黑/无效图的结果，并不代表模型仍在学习。

```
python train.py --opt confs/LOL-v2-real.yml
```

测试

- PSNR：
- SSIM：
- LPIPS：
- 参数量(M)：38.859481
- FLOPS(G)：286.336745472

```
python test.py --opt confs/LOL-v2-real.yml --model_path experiments/LOL-v2-real/models/best_psnr_G.pth

```





# LOLv2-syn

训练

```
python train.py --opt confs/LOL-v2-syn.yml
```

测试

```
python3 test.py --opt confs/LOL-v2-syn.yml --model_path experiments/LOL-v2-syn/models/best_psnr_G.pth
```



