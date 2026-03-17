import torch
import Unet_common as common
from model import Model1


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = Model1().to(device).eval()
    dwt = common.DWT()
    x_cover = torch.rand(1, 3, 64, 64, device=device)
    x_secret = torch.rand(1, 3, 64, 64, device=device)
    x = torch.cat([dwt(x_cover), dwt(x_secret)], dim=1)
    with torch.no_grad():
        stego, r, rcover, rsecret, acover = model(x)
    print('stego:', tuple(stego.shape))
    print('latent:', tuple(r.shape))
    print('rcover:', tuple(rcover.shape))
    print('rsecret:', tuple(rsecret.shape))
    print('acover:', tuple(acover.shape))


if __name__ == '__main__':
    main()
