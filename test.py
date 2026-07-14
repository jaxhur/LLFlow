import glob
import sys
from collections import OrderedDict

from natsort import natsort
import argparse
import options.options as option
from Measure import Measure, psnr
from imresize import imresize
from models import create_model
from data.LoL_dataset import find_paired_image_paths
from utils.complexity import measure_llflow_complexity
import torch
from utils.util import opt_get
import numpy as np
import pandas as pd
import os
import cv2

def fiFindByWildcard(wildcard):
    return natsort.natsorted(glob.glob(wildcard, recursive=True))


def load_model(conf_path, model_path_override=None):
    opt = option.parse(conf_path, is_train=False)
    opt['gpu_ids'] = None
    opt = option.dict_to_nonedict(opt)
    model = create_model(opt)

    model_path = model_path_override or opt_get(opt, ['model_path'], None)
    if not model_path:
        raise ValueError('Specify a checkpoint with --model_path or model_path in the YAML config.')
    if not os.path.isfile(model_path):
        raise FileNotFoundError('Checkpoint does not exist: {}'.format(model_path))
    model.load_network(load_path=model_path, network=model.netG)
    return model, opt, model_path


def predict(model, lr):
    model.feed_data({"LQ": t(lr)}, need_GT=False)
    model.test()
    visuals = model.get_current_visuals(need_GT=False)
    return visuals.get('rlt', visuals.get('NORMAL'))


def t(array): return torch.Tensor(np.expand_dims(array.transpose([2, 0, 1]), axis=0).astype(np.float32)) / 255


def rgb(t): return (
        np.clip((t[0] if len(t.shape) == 4 else t).detach().cpu().numpy().transpose([1, 2, 0]), 0, 1) * 255).astype(
    np.uint8)


def imread(path):
    return cv2.imread(path)[:, :, [2, 1, 0]]


def imwrite(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img[:, :, [2, 1, 0]])


def imCropCenter(img, size):
    h, w, c = img.shape

    h_start = max(h // 2 - size // 2, 0)
    h_end = min(h_start + size, h)

    w_start = max(w // 2 - size // 2, 0)
    w_end = min(w_start + size, w)

    return img[h_start:h_end, w_start:w_end]


def impad(img, top=0, bottom=0, left=0, right=0, color=255):
    return np.pad(img, [(top, bottom), (left, right), (0, 0)], 'reflect')

def hiseq_color_cv2_img(img):
    (b, g, r) = cv2.split(img)
    bH = cv2.equalizeHist(b)
    gH = cv2.equalizeHist(g)
    rH = cv2.equalizeHist(r)
    result = cv2.merge((bH, gH, rH))
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", default="confs/LOL-v1-small.yml")
    parser.add_argument(
        "--use_gt_mean_matching",
        action="store_true",
        help=("Enable the legacy GT-mean brightness matching protocol. Disabled by default "
              "because it uses the target image during evaluation."))
    parser.add_argument('--ssim_mode', choices=['rgb', 'gray'], default='rgb',
                        help='SSIM protocol: RGB-channel average (default) or grayscale.')
    parser.add_argument('--model_path', default=None,
                        help='Checkpoint path. Overrides model_path in the YAML config.')
    parser.add_argument('--complexity_size', type=int, default=256,
                        help='Square input size used for Params/FLOPs statistics.')
    args = parser.parse_args()
    conf_path = args.opt
    conf = conf_path.split('/')[-1].replace('.yml', '')
    model, opt, model_path = load_model(conf_path, args.model_path)
    model.netG = model.netG.cuda()

    lr_dir = opt['dataroot_LR']
    hr_dir = opt['dataroot_GT']

    paired_paths = find_paired_image_paths(lr_dir, hr_dir)

    this_dir = os.path.dirname(os.path.realpath(__file__))
    dataset_name = opt.get('dataset_name', conf)
    # Keep strict and legacy outputs separate so their metrics are never mixed.
    test_dir = os.path.join(this_dir, 'test_result', dataset_name)
    if args.use_gt_mean_matching:
        test_dir = os.path.join(test_dir, 'gt_mean_matched')
    # Different SSIM protocols are not comparable, so they must not reuse a cached CSV.
    test_dir = os.path.join(test_dir, 'ssim_{}'.format(args.ssim_mode))
    enhanced_dir = os.path.join(test_dir, 'enhanced')
    print(f"Out dir: {test_dir}")
    print(f"GT-mean brightness matching: {args.use_gt_mean_matching}")
    print(f"SSIM mode: {args.ssim_mode}")

    measure = Measure(use_gpu=False, ssim_mode=args.ssim_mode)

    per_image_path = os.path.join(test_dir, 'per_image_metrics.csv')

    if os.path.isfile(per_image_path):
        df = pd.read_csv(per_image_path)
    else:
        df = None

    scale = opt['scale']

    pad_factor = 2
    complexity = measure_llflow_complexity(
        model,
        input_size=(3, args.complexity_size, args.complexity_size),
        device=torch.device('cuda'),
    )
    print('Params(M): {params_m:.4f}, FLOPs(G): {flops_g:.4f}, input: {input_size}'.format(**complexity))

    for idx_test, (lr_path, hr_path, relative_path) in enumerate(paired_paths):

        lr = imread(lr_path)
        hr = imread(hr_path)
        his = hiseq_color_cv2_img(lr)
        if opt.get("histeq_as_input", False):
            lr = his
        
        # Pad image to be % 2
        h, w, c = lr.shape
        lq_orig = lr.copy()
        lr = impad(lr, bottom=int(np.ceil(h / pad_factor) * pad_factor - h),
                   right=int(np.ceil(w / pad_factor) * pad_factor - w))
        
        lr_t = t(lr)
        if opt["datasets"]["train"].get("log_low", False):
            lr_t = torch.log(torch.clamp(lr_t + 1e-3, min=1e-3))
        if opt.get("concat_histeq", False):
            his = t(his)
            lr_t = torch.cat([lr_t, his], dim=1)
        heat = 0
    
        if df is not None and 'image' in df and relative_path in set(df['image']):
            continue
        with torch.cuda.amp.autocast():
            sr_t = model.get_sr(lq=lr_t.cuda(), heat=None)

        if args.use_gt_mean_matching:
            # This legacy protocol uses GT brightness and must not be used for strict inference metrics.
            # We follow a similar way of 'Kind' to finetune the overall brightness as illustrated in Line 73 (https://github.com/zhangyhuaee/KinD/blob/master/evaluate_LOLdataset.py).
            # A normally-exposed image can also be obtained without finetuning the global brightness and we can achvieve compatible performance in terms of SSIM and LPIPS.
            mean_out = sr_t.view(sr_t.shape[0], -1).mean(dim=1)
            mean_gt = cv2.cvtColor(hr.astype(np.float32), cv2.COLOR_BGR2GRAY).mean() / 255
            sr = rgb(torch.clamp(sr_t * (mean_gt / mean_out), 0, 1))
        else:
            # Strict evaluation: the output is produced from the low-light image alone.
            sr = rgb(torch.clamp(sr_t, 0, 1))
        sr = sr[:h * scale, :w * scale]

        path_out_sr = os.path.join(enhanced_dir, relative_path)

        imwrite(path_out_sr, sr)

        meas = OrderedDict(dataset=dataset_name, image=relative_path, heat=heat,
                           ssim_mode=args.ssim_mode)
        meas['PSNR'], meas['SSIM'], meas['LPIPS'] = measure.measure(sr, hr)

        lr_reconstruct_rgb = imresize(sr, 1 / opt['scale'])
        meas['LRC PSNR'] = psnr(lq_orig, lr_reconstruct_rgb)

        str_out = format_measurements(meas)
        print(str_out)

        df = pd.DataFrame([meas]) if df is None else pd.concat([pd.DataFrame([meas]), df])

        # df.to_csv(path_out_measures + "_", index=False)
        # os.rename(path_out_measures + "_", path_out_measures)

    if df is None or df.empty:
        raise RuntimeError('No paired images were evaluated.')
    df.to_csv(per_image_path, index=False)

    summary = OrderedDict(
        dataset=dataset_name,
        train_split=opt.get('train_split', ''),
        test_split=opt.get('test_split', ''),
        ssim_mode=args.ssim_mode,
        gt_mean_matching=args.use_gt_mean_matching,
        psnr=df['PSNR'].mean(),
        ssim=df['SSIM'].mean(),
        lpips=df['LPIPS'].mean(),
        params_m=complexity['params_m'],
        flops_g=complexity['flops_g'],
        input_size=complexity['input_size'],
        checkpoint=os.path.abspath(model_path),
        enhanced_images=os.path.abspath(enhanced_dir),
        metric_source='project_eval',
        complexity_tool=complexity['complexity_tool'],
        complexity_note=complexity['complexity_note'],
    )
    metric_path = os.path.join(test_dir, 'metric.csv')
    pd.DataFrame([summary]).to_csv(metric_path, index=False)
    print('Mean [{}]: PSNR: {:.4f}, SSIM: {:.4f}, LPIPS: {:.4f}'.format(
        args.ssim_mode, summary['psnr'], summary['ssim'], summary['lpips']))
    print('Results in: {}'.format(metric_path))


def format_measurements(meas):
    s_out = []
    for k, v in meas.items():
        v = f"{v:0.2f}" if isinstance(v, float) else v
        s_out.append(f"{k}: {v}")
    str_out = ", ".join(s_out)
    return str_out


if __name__ == "__main__":
    main()
