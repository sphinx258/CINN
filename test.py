import math
import time
from pathlib import Path

import numpy as np
import torch

import config as c
import datasets
from calculate_PSNR_SSIM import calculate_psnr, calculate_ssim
from model import Model1, Model2, init_model
import Unet_common as common

try:
    import lpips
except Exception:
    lpips = None


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_model():
    net = Model1() if c.stage == 'stage1' else Model2()
    net.to(device)
    init_model(net)
    return net


def load_checkpoint(name, net, optim=None):
    state_dicts = torch.load(name, map_location=device)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    filtered_network_state_dict = {k: v for k, v in network_state_dict.items() if k in net.state_dict()}
    net.load_state_dict(filtered_network_state_dict, strict=False)
    if optim is not None and 'opt' in state_dicts:
        try:
            optim.load_state_dict(state_dicts['opt'])
        except Exception as exc:
            print(f'Cannot load optimizer: {exc}')


def tensor_to_hwc_uint8(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().clamp(0, 1)
    if x.dim() == 4:
        x = x[0]
    x = x.permute(1, 2, 0).numpy() * 255.0
    return x.astype(np.uint8)


def main():
    if len(datasets.testloader) == 0:
        print(f'No test images found in {c.TEST_PATH}')
        return

    net = build_model()
    params_trainable = list(filter(lambda p: p.requires_grad, net.parameters()))
    optim = torch.optim.Adam(params_trainable, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)

    if c.MODEL_PATH:
        load_checkpoint(c.MODEL_PATH + c.suffix, net, optim)
    else:
        print('MODEL_PATH is empty, using randomly initialized weights for a smoke test.')

    net.eval()
    dwt = common.DWT()
    iwt = common.IWT()
    lpips_model = lpips.LPIPS(net='alex').to(device) if lpips is not None else None

    num = 0
    test_log = Path('test_log.txt')
    if test_log.exists():
        test_log.unlink()

    test_result = {
        'psnr_cover_acover': 0.0,
        'ssim_cover_acover': 0.0,
        'lpips_cover_acover': 0.0,
        'psnr_acover_stego': 0.0,
        'ssim_acover_stego': 0.0,
        'lpips_acover_stego': 0.0,
        'psnr_secret_rsecret': 0.0,
        'ssim_secret_rsecret': 0.0,
        'lpips_secret_rsecret': 0.0,
    }

    start_time = time.time()
    with torch.no_grad():
        for i, data in enumerate(datasets.testloader):
            data = data.to(device)
            cover = data[data.shape[0] // 2:]
            secret = data[:data.shape[0] // 2]
            if cover.shape[0] == 0 or secret.shape[0] == 0:
                continue

            cover_input = dwt(cover)
            secret_input = dwt(secret)
            input_img = torch.cat((cover_input, secret_input), 1)
            stego, r, rcover, rsecret, acover = net(input_img)

            stego = iwt(stego)
            rcover = iwt(rcover)
            rsecret = iwt(rsecret)
            acover = iwt(acover)

            cover_img = tensor_to_hwc_uint8(cover)
            secret_img = tensor_to_hwc_uint8(secret)
            stego_img = tensor_to_hwc_uint8(stego)
            acover_img = tensor_to_hwc_uint8(acover)
            rsecret_img = tensor_to_hwc_uint8(rsecret)

            lpips_cover_acover = float(lpips_model(acover, cover).item()) if lpips_model is not None else 0.0
            lpips_acover_stego = float(lpips_model(stego, acover).item()) if lpips_model is not None else 0.0
            lpips_secret_rsecret = float(lpips_model(rsecret, secret).item()) if lpips_model is not None else 0.0

            result = {
                'psnr_cover_acover': calculate_psnr(cover_img, acover_img),
                'ssim_cover_acover': calculate_ssim(cover_img, acover_img),
                'lpips_cover_acover': lpips_cover_acover,
                'psnr_acover_stego': calculate_psnr(acover_img, stego_img),
                'ssim_acover_stego': calculate_ssim(acover_img, stego_img),
                'lpips_acover_stego': lpips_acover_stego,
                'psnr_secret_rsecret': calculate_psnr(secret_img, rsecret_img),
                'ssim_secret_rsecret': calculate_ssim(secret_img, rsecret_img),
                'lpips_secret_rsecret': lpips_secret_rsecret,
            }

            for key in result:
                test_result[key] += float(result[key])

            num += 1
            content = 'Image ' + str(i) + ' :\n' + ','.join([f'{k}={v}' for k, v in result.items()]) + '\n'
            with open(test_log, 'a', encoding='utf-8') as file:
                file.write(content)
            print(content)

    end_time = time.time()
    print('Total inference time:', end_time - start_time, 'seconds')

    if num == 0:
        print('No valid test batches were produced.')
        return

    content = 'Average :\n' + ','.join([f'{k}={test_result[k] / num}' for k in test_result]) + '\n'
    with open(test_log, 'a', encoding='utf-8') as file:
        file.write(content)
    print(content)


if __name__ == '__main__':
    main()
