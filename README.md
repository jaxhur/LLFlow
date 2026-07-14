

检查一下当前代码是否符合我的复现要求

修改代码使其符合我的复现要求，尽量减少大篇幅修改代码

- 根据当前数据集目录修改一下对应的目录、yaml配置文件
- 分开复现LOL-v2-syn、LOL-v2-real 分别训练测试，
- 修改训练代码：使其能够输出剩余时间ETA；周期性输出PSNR和SSIM；周期性的保存训练权重，以便断点续传；执行训练命令时，如果存在权重则自动加载最新的权重而不需要我指定；训练时的验证集使用完整测试集，而不是训练集的部分
- 测试脚本：使其能够保存增强图，输出在三个数据集的PSNR、SSIM、LPIPS的均值、以及模型的Params(M)、TFLOPs(G)评价指标并保存到metric.csv；测试结果统一放到项目根目录的test_result/<数据集名>目录下；
- 图片配对时改为按同名相对路径映射

<img src="img/README_img/framework.png" alt="Framework" style="zoom:67%;" />

### Quantitative results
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

```
python train.py --opt confs/LOL-v1.yml
```

训练输出

```
experiments/LOL-v1/
experiments/LOL-v2-syn/
experiments/LOL-v2-real/
```

测试

```
python test.py --opt confs/LOL-v1.yml --model_path experiments/LOL-v1/models/best_psnr_G.pth
```

严格测试默认关闭 GT 均值匹配；`--use_gt_mean_matching` 仅用于复现旧协议，不作为正式结果。

```
python train.py --opt confs/LOL-v1-small.yml --use_gt_mean_matching
```

测试输出

```
test_result/LOL-v1/enhanced/
test_result/LOL-v1/per_image_metrics.csv
test_result/LOL-v1/metric.csv
```



# LOLv2-real

训练

```
python train.py --opt confs/LOL-v2-real.yml
```

测试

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
python test.py --opt confs/LOL-v2-syn.yml --model_path experiments/LOL-v2-syn/models/best_psnr_G.pth
```



