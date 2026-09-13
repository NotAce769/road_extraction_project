import torch
import torch.nn as nn
from src.models.unet import DoubleConv

class TransformerBottleneck(nn.Module):
    def __init__(self, dim, num_heads=8, num_layers=2):
        super().__init__()
        # PyTorch native Transformer Encoder layer
        # batch_first=True means tensors are shaped (Batch, Sequence, Features)
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        """
        Transforms the CNN feature map into a 1D sequence, applies self-attention,
        and reshapes it back into a 2D feature map.
        """
        B, C, H, W = x.shape
        
        # 1. Flatten spatial dimensions into a sequence of tokens/patches
        # (Batch, Channels, H, W) -> (Batch, Channels, H*W) -> (Batch, H*W, Channels)
        x_seq = x.view(B, C, -1).permute(0, 2, 1)
        
        # 2. Apply Multi-Head Self-Attention
        x_transformed = self.transformer(x_seq)
        
        # 3. Reshape back to CNN image format
        # (Batch, H*W, Channels) -> (Batch, Channels, H*W) -> (Batch, Channels, H, W)
        x_out = x_transformed.permute(0, 2, 1).view(B, C, H, W)
        
        return x_out

class HybridUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(HybridUNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # CNN Encoder
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Transformer Bottleneck (Replaces standard CNN bottleneck)
        bottleneck_dim = features[-1]
        self.bottleneck_cnn = DoubleConv(bottleneck_dim, bottleneck_dim * 2)
        self.bottleneck_transformer = TransformerBottleneck(dim=bottleneck_dim * 2, num_heads=8, num_layers=2)

        # CNN Decoder
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Downsampling
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Global Context via Transformer
        x = self.bottleneck_cnn(x)
        x = self.bottleneck_transformer(x)
        
        skip_connections = skip_connections[::-1]

        # Upsampling
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape != skip_connection.shape:
                x = nn.functional.interpolate(x, size=skip_connection.shape[2:])

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)

if __name__ == "__main__":
    # Local unit test to verify the Hybrid tensor math
    x = torch.randn((4, 3, 256, 256))
    model = HybridUNet()
    preds = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {preds.shape}")
    print("CNN-Transformer Hybrid architecture successfully compiled!")