import torch
from torch import nn
from typing import List

# Assume U-Net components are available in the swin file for import
from model_swin_transformer import Encoder as SwinEncoder, UnetDecoder, SegmentationHead
from temporal_modules import ConvLSTM # Import the new temporal module

class SpatioTemporalFloodModel(nn.Module):
    """
    Hybrid Spatio-Temporal Deep Learning Framework for Multi-Source Flood Mapping.
    Combines Swin Transformer (Spatial) and ConvLSTM (Temporal).
    """
    def __init__(self, time_steps: int = 3, total_input_channels: int = 15):
        super().__init__()
        self.T = time_steps
        
        # --- 1. Spatial Encoder (Objective 2: Swin Transformer) ---
        # Note: The SwinEncoder must be modified to accept the new total_input_channels
        self.spatial_encoder = SwinEncoder(in_chans=total_input_channels)
        
        # The bottleneck feature (deepest feature) is used for temporal modeling
        # Assumes the last channel count from out_channels is the bottleneck feature
        bottleneck_channels = self.spatial_encoder.out_channels[-1] 
        
        # --- 2. Temporal Modeling (Objective 3: ConvLSTM) ---
        self.temporal_module = ConvLSTM(
            input_dim=bottleneck_channels,
            hidden_dim=bottleneck_channels, 
            kernel_size=(3, 3),
            num_layers=1,
            batch_first=True
        )

        # --- 3. U-Net Decoder ---
        # Note: Decoder relies on skip connections from the Encoder
        self.decoder = UnetDecoder(
            encoder_channels=self.spatial_encoder.out_channels,
            # Adjust these decoder channels if your base model uses different values
            decoder_channels=(256, 128, 64, 32), 
            n_blocks=len(self.spatial_encoder.out_channels) - 1
        )
        
        # --- 4. Segmentation Head ---
        self.segmentation_head = SegmentationHead(
            in_channels=32, 
            out_channels=2, # Binary classification: Flooded (1) / Non-Flooded (0)
        )
        
    def forward(self, X_seq: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the spatio-temporal model.
        
        :param X_seq: Sequence of multi-source images (B, T, C, H, W).
        :return: Segmentation mask for the last time step T (B, 2, H, W).
        """
        # X_seq shape: (B, T, C, H, W)
        B, T, C, H, W = X_seq.shape
        
        # --- 1. Spatial Feature Extraction (Across all time steps) ---
        # Flatten B and T dimensions: (B*T, C, H, W)
        X_flat = X_seq.view(B * T, C, H, W)
        
        # Get all multiscale features from Swin
        all_spatial_features_flat: List[torch.Tensor] = self.spatial_encoder(X_flat)
        
        # Isolate the bottleneck feature for temporal modeling (last feature map)
        bottleneck_feature_flat = all_spatial_features_flat[-1]
        
        # Reshape bottleneck feature back to sequence: (B, T, C_b, H_b, W_b)
        _, C_b, H_b, W_b = bottleneck_feature_flat.shape
        bottleneck_sequence = bottleneck_feature_flat.view(B, T, C_b, H_b, W_b)
        
        # --- 2. Temporal Modeling ---
        # Get the hidden state at the LAST time step (H_T)
        last_hidden_state = self.temporal_module(bottleneck_sequence)
        # last_hidden_state shape: (B, C_b, H_b, W_b)
        
        # --- 3. Fusion (Objective 4: Spatial + Temporal) ---
        
        # Get the spatial features corresponding ONLY to the final image X_T
        # We slice the features that correspond to the last (B * T - B) indices 
        # in the flattened list (i.e., the last B items).
        
        features_T = []
        for i, f_flat in enumerate(all_spatial_features_flat):
            # Features are (B*T, C_i, H_i, W_i). We take the last B elements (time T)
            f_T = f_flat.view(B, T, *f_flat.shape[1:])[ : , T-1, ...]
            features_T.append(f_T)
        
        # Fusion: Replace the bottleneck feature of the T-th image (features_T[-1]) 
        # with the temporally-fused feature (last_hidden_state).
        fused_features = list(features_T)
        fused_features[-1] = last_hidden_state 
        
        # --- 4. Decoder and Segmentation ---
        decoder_output = self.decoder(*fused_features)
        masks = self.segmentation_head(decoder_output)

        return masks
