import torch
import torch.nn as nn
import config as c
from invnet import InvNet


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class InvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = InvNet()

    def forward(self, x: torch.Tensor, rev: bool = False) -> torch.Tensor:
        return self.model(x, rev=rev)


class BasicBlock(nn.Module):
    def __init__(self, inchannel: int, outchannel: int):
        super().__init__()
        self.conv1 = nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(outchannel)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(outchannel)
        self.proj = nn.Identity() if inchannel == outchannel else nn.Conv2d(inchannel, outchannel, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.proj(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        return self.relu(out)


class AdjustModel(nn.Module):
    def __init__(self, channel: int = 12):
        super().__init__()
        self.encode_Convx = nn.Sequential(
            nn.Conv2d(channel, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.encode_Convy = nn.Sequential(
            nn.Conv2d(channel, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.res_blocks = nn.Sequential(*[BasicBlock(128, 128) for _ in range(8)])
        self.relu = nn.ReLU(inplace=True)
        self.decode_Conv = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, channel, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.encode_Convx(x)
        y = self.encode_Convy(y)
        x = self.res_blocks(x)
        x = self.relu(x + y)
        return self.decode_Conv(x)


class Interact(nn.Module):
    def __init__(self):
        super().__init__()
        in_channels = 4 * c.channels_in
        self.convup = nn.Conv2d(in_channels, 32 * in_channels, 3, 1, 1, groups=c.channels_in)
        self.sigmoid = nn.Sigmoid()
        self.convdown = nn.Conv2d(32 * in_channels, in_channels, 3, 1, 1, groups=in_channels)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x = self.convup(x)
        y = self.convup(y)
        x_11, x_12 = torch.split(x, x.size(1) // 2, dim=1)
        y_21, y_22 = torch.split(y, y.size(1) // 2, dim=1)
        x_weight = x_11 * y_22
        y_weight = x_12 * y_21
        weight = self.sigmoid(torch.cat([x_weight, y_weight], dim=1))
        x = self.convdown(x * weight)
        y = self.convdown(y * weight)
        return x, y


class _BaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.invmodel = InvModel()
        self.adjustmodel = AdjustModel()
        self.interact = Interact()

    def _sample_z(self, r: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(r)

    def _run(self, acover: torch.Tensor, secret: torch.Tensor):
        precover, presecret = self.interact(acover, secret)
        x = torch.cat((precover, presecret), 1)
        out = self.invmodel(x)
        stego = out.narrow(1, 0, 4 * c.channels_in)
        r = out.narrow(1, 4 * c.channels_in, out.shape[1] - 4 * c.channels_in)

        z = self._sample_z(r)
        output_rev = torch.cat((stego, z), 1)
        output_image = self.invmodel(output_rev, rev=True)

        rcover = output_image.narrow(1, 0, 4 * c.channels_in)
        rsecret = output_image.narrow(1, 4 * c.channels_in, output_image.shape[1] - 4 * c.channels_in)
        r_vec = r.reshape([stego.shape[0], -1])
        return stego, r_vec, rcover, rsecret, acover


class Model1(_BaseModel):
    def forward(self, x: torch.Tensor):
        cover = x.narrow(1, 0, 4 * c.channels_in)
        secret = x.narrow(1, 4 * c.channels_in, x.shape[1] - 4 * c.channels_in)
        acover = cover
        return self._run(acover, secret)


class Model2(_BaseModel):
    def forward(self, x: torch.Tensor):
        cover = x.narrow(1, 0, 4 * c.channels_in)
        secret = x.narrow(1, 4 * c.channels_in, x.shape[1] - 4 * c.channels_in)
        acover = self.adjustmodel(cover, secret)
        return self._run(acover, secret)


def init_model(mod: nn.Module):
    for key, param in mod.named_parameters():
        split = key.split('.')
        if param.requires_grad:
            param.data = c.init_scale * torch.randn(param.data.shape, device=param.device)
            if len(split) >= 2 and split[-2] == 'conv5':
                param.data.fill_(0.0)
