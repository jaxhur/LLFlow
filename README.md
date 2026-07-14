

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
git clone https://github.com/wyf0912/LLFlow.git
conda create --name LLFlow python=3.8
conda activate LLFlow
cd LLFlow
pip install -r requirements.txt
```


# 数据集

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





# 原项目的测试



1. Modify the paths to dataset and pre-trained mode. You need to modify the following path in the config files in `./confs`
```python
#### Test Settings
dataroot_unpaired # needed for testing with unpaired data
dataroot_GT # needed for testing with paired data
dataroot_LR # needed for testing with paired data
model_path
```
2. Test the model

To test the model with paired data and obtain the evaluation results, e.g., PSNR, SSIM, and LPIPS. You need to specify the data path ```dataroot_LR```, ```dataroot_GT```, and model path ```model_path``` in the config file. Then run
```bash
python test.py --opt your_config_path
# You need to specify an appropriate config file since it stores the config of the model, e.g., the number of layers.
```

The paired test command uses strict inference by default: the enhanced output is generated from the low-light input only. To reproduce the legacy LLFlow evaluation protocol that rescales each output using the paired GT image mean, explicitly enable it:
```bash
python test.py --opt your_config_path --use_gt_mean_matching
```
Strict results are written directly to `test_result/<dataset-name>`; legacy results use its `gt_mean_matched` subdirectory. Use the strict mode for your reproducible LOL-v1/LOL-v2 experiments.





### Reproduction configurations

The current workspace already stores extracted datasets in `data/LOL-v1` and `data/LOL-v2`. The three configurations intentionally keep the datasets separate:

```bash
# LOL-v1
python train.py --opt confs/LOL-v1.yml
python test.py --opt confs/LOL-v1.yml --model_path ../experiments/LOL-v1/models/best_psnr_G.pth

# LOL-v2 synthetic
python train.py --opt confs/LOL-v2-syn.yml
python test.py --opt confs/LOL-v2-syn.yml --model_path ../experiments/LOL-v2-syn/models/best_psnr_G.pth

# LOL-v2 real-captured
python train.py --opt confs/LOL-v2-real.yml
python test.py --opt confs/LOL-v2-real.yml --model_path ../experiments/LOL-v2-real/models/best_psnr_G.pth
```

Each training configuration uses `resume_state: auto`: rerunning the same command resumes the newest saved training state. Validation uses the complete matching test split. The test command writes enhanced images, `per_image_metrics.csv`, and mean metrics in `metric.csv` to `test_result/<dataset-name>`. Params(M) and FLOPs(G) are measured with THOP on `1x3x256x256` by default; use `--complexity_size` to change that input size.

To test the model with unpaired data, you need to specify the unpaired data path ```dataroot_unpaired```, and model path ```model_path``` in the config file. Then run
```bash
python test_unpaired.py --opt your_config_path -n results_folder_name
# You need to specify an appropriate config file since it stores the config of the model, e.g., the number of layers.
```
You can check the output in `../results`.
### Train
You need to modify the following terms 
```python
datasets.train.root
datasets.val.root
gpu_ids: [0] # Our model can be trained using a single GPU with memory>20GB. You can also train the model using multiple GPUs by adding more GPU ids in it.
```
2. Train the network.
```bash
python train.py --opt your_config_path
```

Training validation also uses strict metrics by default. Add `--use_gt_mean_matching` only when you need the legacy GT-mean matched validation PSNR and saved images; this option does not change the optimization loss.





```
python train.py --opt confs/LOL-v1-small.yml --use_gt_mean_matching
```





# LOLv1

训练

```
python train.py --opt confs/LOL-v1.yml
```

训练输出

```
../experiments/LOL-v1/
../experiments/LOL-v2-syn/
../experiments/LOL-v2-real/
```

测试

```
python test.py --opt confs/LOL-v1.yml --model_path ../experiments/LOL-v1/models/best_psnr_G.pth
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
python test.py --opt confs/LOL-v2-real.yml --model_path ../experiments/LOL-v2-real/models/best_psnr_G.pth
```





# LOLv2-syn

训练

```
python train.py --opt confs/LOL-v2-syn.yml
```

测试

```
python test.py --opt confs/LOL-v2-syn.yml --model_path ../experiments/LOL-v2-syn/models/best_psnr_G.pth
```



