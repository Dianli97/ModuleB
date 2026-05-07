import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNNNet(nn.Module):
    """Lightweight 1D CNN baseline that was previously named I2CNet."""

    def __init__(self, in_planes: int, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_planes, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) — expects C=8, L=100
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        return logits


class ResidualTCNBlock(nn.Module):
    """Residual block with dilated convolutions for temporal receptive field growth."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class DilatedTCNNet(nn.Module):
    """Main dilated TCN-style model with residual dilated conv blocks."""

    def __init__(self, in_planes: int, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_planes, 32, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        dilations = [1, 2, 4, 8]
        self.blocks = nn.Sequential(*[ResidualTCNBlock(64, d) for d in dilations])

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) — expects C=8, L=100
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x).squeeze(-1)  # (B, 64)
        logits = self.fc(x)
        return logits


class I2CNet(nn.Module):
    """Wrapper that selects between the dilated TCN backbone and the simple CNN."""

    def __init__(self, in_planes: int, num_classes: int, model_type: str = "dilated"):
        super().__init__()
        model_type = model_type.lower()
        if model_type == "simple":
            self.backbone = SimpleCNNNet(in_planes, num_classes)
        elif model_type == "dilated":
            self.backbone = DilatedTCNNet(in_planes, num_classes)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.model_type = model_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


if __name__ == "__main__":
    dummy = torch.randn(4, 8, 100)

    simple_model = I2CNet(in_planes=8, num_classes=6, model_type="simple")
    dilated_model = I2CNet(in_planes=8, num_classes=6, model_type="dilated")

    simple_out = simple_model(dummy)
    dilated_out = dilated_model(dummy)

    print("Simple mode output shape:", simple_out.shape)
    print("Dilated mode output shape:", dilated_out.shape)
