import logging
import math
import warnings
from pathlib import Path

import numpy as np
import torch

import config as c
import datasets
import util
from calculate_PSNR_SSIM import calculate_psnr, calculate_mae, calculate_rmse
from model import Model1, Model2, init_model
import Unet_common as common

try:
    from tensorboardX import SummaryWriter
except Exception:
    SummaryWriter = None


warnings.filterwarnings("ignore")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def low_frequency_loss(ll_input, gt_input):
    return torch.nn.functional.mse_loss(ll_input, gt_input, reduction='sum')


def truncation_loss(latent_vec):
    return torch.mean(latent_vec ** 2)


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


def build_model():
    if c.stage == 'stage1':
        net = Model1()
    else:
        net = Model2()
    net.to(device)
    if not c.train_next:
        init_model(net)
    return net


def main():
    util.setup_logger('train', str(c.LOG_PATH), 'train', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('train')

    if len(datasets.trainloader) == 0:
        logger.warning('No training images found in %s', c.TRAIN_PATH)
        return

    net = build_model()
    if c.stage == 'stage1':
        for p in net.adjustmodel.parameters():
            p.requires_grad = False
    elif c.stage == 'stage2':
        for p in net.invmodel.parameters():
            p.requires_grad = False
        for p in net.interact.parameters():
            p.requires_grad = False

    params_trainable = list(filter(lambda p: p.requires_grad, net.parameters()))
    optim = torch.optim.Adam(params_trainable, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, c.weight_step, gamma=c.gamma)

    if c.train_next and c.MODEL_PATH:
        load_checkpoint(c.MODEL_PATH + c.suffix, net, optim)

    dwt = common.DWT()
    iwt = common.IWT()
    writer = SummaryWriter(comment='cinn_clean', filename_suffix='stego') if SummaryWriter is not None else None

    logger.info(net)
    Path(c.MODEL_DIR).mkdir(parents=True, exist_ok=True)

    for i_epoch in range(c.epochs):
        net.train()
        loss_history = []

        for data in datasets.trainloader:
            data = data.to(device)
            cover = data[data.shape[0] // 2:]
            secret = data[:data.shape[0] // 2]
            if cover.shape[0] == 0 or secret.shape[0] == 0:
                continue

            cover_input = dwt(cover)
            secret_input = dwt(secret)
            input_img = torch.cat((cover_input, secret_input), 1)
            stego_out, r, rcover, rsecret, acover_out = net(input_img)

            stego = iwt(stego_out)
            rcover = iwt(rcover)
            rsecret = iwt(rsecret)
            acover = iwt(acover_out)

            g_loss1 = torch.mean(torch.sum((stego - acover) ** 2, dim=(1, 2, 3)))
            g_loss2 = torch.mean(torch.sum((cover - acover) ** 2, dim=(1, 2, 3)))
            r_loss1 = torch.mean(torch.sum(torch.abs(rsecret - secret), dim=(1, 2, 3)))
            r_loss2 = torch.mean(torch.sum(torch.abs(rcover - acover), dim=(1, 2, 3)))
            stego_low = stego_out.narrow(1, 0, c.channels_in)
            reference_low = cover_input.narrow(1, 0, c.channels_in) if c.stage == 'stage1' else acover_out.narrow(1, 0, c.channels_in)
            l_loss = low_frequency_loss(stego_low, reference_low)
            t_loss = truncation_loss(r)
            total_loss = 1.0 * r_loss1 + 0.1 * r_loss2 + 32 * g_loss1 + 16 * l_loss + 1e-4 * t_loss
            if c.stage != 'stage1':
                total_loss = total_loss + 32 * g_loss2

            optim.zero_grad()
            total_loss.backward()
            optim.step()
            loss_history.append(total_loss.item())

        scheduler.step()
        mean_loss = float(np.mean(loss_history)) if loss_history else float('nan')
        logger.info('Epoch %d | loss=%.6f | lr=%.6e', i_epoch + 1, mean_loss, optim.param_groups[0]['lr'])
        if writer is not None and not math.isnan(mean_loss):
            writer.add_scalar('train/loss', mean_loss, i_epoch + 1)

        if (i_epoch + 1) % c.SAVE_freq == 0:
            save_path = Path(c.MODEL_DIR) / f'epoch_{i_epoch + 1:04d}.pth'
            torch.save({'net': net.state_dict(), 'opt': optim.state_dict(), 'epoch': i_epoch + 1}, save_path)

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()
