import torch
import torch.nn as nn
from typing import Tuple

class ConvLSTMCell(nn.Module):
    """
    ConvLSTM Cell implementation.
    Processes a single time step in the ConvLSTM layer.
    """
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: Tuple[int, int], bias: bool):
        super(ConvLSTMCell, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.padding = kernel_size[0] // 2 # Ensure output size matches input size
        
        # Combined convolutional layer for the four gates (i, f, o, g)
        self.conv = nn.Conv2d(in_channels=input_dim + hidden_dim,
                              out_channels=4 * hidden_dim, # 4 gates * hidden_dim
                              kernel_size=kernel_size,
                              padding=self.padding,
                              bias=bias)

    def forward(self, input_tensor: torch.Tensor, cur_state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the next hidden state and cell state.
        
        :param input_tensor: Feature map input at current time step (B, C, H, W).
        :param cur_state: Current hidden state (h_cur) and cell state (c_cur).
        :return: Next hidden state (h_next) and cell state (c_next).
        """
        h_cur, c_cur = cur_state
        
        # Concatenate input and hidden state along the channel dimension
        combined = torch.cat([input_tensor, h_cur], dim=1)
        
        # Apply convolution
        combined_conv = self.conv(combined)
        
        # Split into gates: i=input, f=forget, o=output, g=cell
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        # Update cell state (C_t) and hidden state (H_t)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

class ConvLSTM(nn.Module):
    """
    ConvLSTM layer to process a sequence of feature maps.
    """
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: Tuple[int, int], num_layers: int = 1, batch_first: bool = True, bias: bool = True):
        super(ConvLSTM, self).__init__()
        
        if num_layers != 1:
            print("WARNING: Synopsis suggests 1 layer. Using only the first layer defined.")

        # Create a single ConvLSTMCell instance
        self.cell = ConvLSTMCell(input_dim=input_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, bias=bias)
        self.hidden_dim = hidden_dim
        self.batch_first = batch_first
    
    def forward(self, input_tensor: torch.Tensor, hidden_state: Tuple[torch.Tensor, torch.Tensor] = None) -> torch.Tensor:
        """
        :param input_tensor: Sequence of feature maps (B, T, C, H, W).
        :param hidden_state: Optional initial (h_0, c_0) state.
        :return: Last hidden state (h_T) which captures the sequence context (B, C, H, W).
        """
        if not self.batch_first:
            # Reshape T x B x C x H x W -> B x T x C x H x W
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4) 
            
        b, seq_len, _, h, w = input_tensor.size()
        
        # Initialize hidden and cell states (h_0, c_0) if not provided
        if hidden_state is None:
            device = input_tensor.device
            c_h = (torch.zeros(b, self.hidden_dim, h, w, device=device),
                   torch.zeros(b, self.hidden_dim, h, w, device=device))
        else:
             c_h = hidden_state
        
        # Iterate through the sequence of time steps
        for t in range(seq_len):
            input_t = input_tensor[:, t, :, :, :] # Get B x C x H x W at time t
            c_h = self.cell(input_t, c_h)
            
        # Return the last hidden state (h_T)
        return c_h[0] 
