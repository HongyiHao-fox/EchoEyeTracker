"""GazeTrak gaze regressor (Sec 3.2.2).

ResNet-18 encoder over the 16-channel echo-profile image (26 frames x 60
pixels), followed by a fully connected decoder that outputs the gaze point
(x, y), normalised to the screen size (0..1).
"""

import torch
import torch.nn as nn
import torchvision.models as models


class GazeTrakModel(nn.Module):
    def __init__(self, in_channels: int = 16, output_dim: int = 2, pretrained: bool = False, hidden_dim: int = 256):
        """
        Args:
            in_channels: echo-profile channels, 8 microphones x 2 speakers = 16.
            output_dim: 2 for (x, y).
            pretrained: start the encoder from ImageNet weights (not used in the paper).
            hidden_dim: width of the hidden decoder layer.
        """
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        encoder = models.resnet18(weights=weights)

        # The first layer takes 16 echo-profile channels instead of 3 colour
        # channels. Echo profiles look nothing like photos, so it starts from a
        # fresh initialisation even when the rest is pretrained.
        old = encoder.conv1
        encoder.conv1 = nn.Conv2d(
            in_channels, old.out_channels, kernel_size=old.kernel_size,
            stride=old.stride, padding=old.padding, bias=False,
        )
        nn.init.kaiming_normal_(encoder.conv1.weight, mode="fan_out", nonlinearity="relu")

        feature_dim = encoder.fc.in_features  # 512
        encoder.fc = nn.Identity()
        self.encoder = encoder
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 16, 26, 60) -> (batch, 2) normalised gaze (x, y)."""
        return self.decoder(self.encoder(x))


def finetune(model, dataloader, epochs=3, learning_rate=1e-3, device="cpu", trainable="io"):
    """Fine-tune on the 15 s calibration recorded before a session (Sec 6.1).

    The paper gives no details for this step. The calibration shows only five
    points, so fine-tuning everything at a high learning rate pulls every
    prediction toward them. Defaults: only the first convolution (adapts to
    the remounted echo pattern) and the decoder are trained, at 10x below the
    training learning rate, with BatchNorm statistics frozen.
    trainable="all" updates every layer instead.
    """
    model = model.to(device)
    criterion = nn.MSELoss()

    for p in model.parameters():
        p.requires_grad = trainable == "all"
    if trainable == "io":
        for module in (model.encoder.conv1, model.decoder):
            for p in module.parameters():
                p.requires_grad = True
    elif trainable != "all":
        raise ValueError("trainable must be 'all' or 'io'.")

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    for epoch in range(epochs):
        total, count = 0.0, 0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * inputs.size(0)
            count += inputs.size(0)
        print(f"    calibration epoch {epoch + 1}/{epochs}: loss {total / max(count, 1):.5f}")

    for p in model.parameters():
        p.requires_grad = True
    model.eval()
    return model
