import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Feedforward(nn.Module):
    def __init__(self, num_features):
        super(Feedforward, self).__init__()
        self.layers = nn.ModuleList([nn.Linear(i, o) for (i, o) in zip(num_features[:-1], num_features[1:])])
        self.norms = nn.ModuleList([nn.LayerNorm([o,]) for (i, o) in zip(num_features[:-1], num_features[1:])])
        self.acts = nn.ModuleList([nn.PReLU() for (i, o) in zip(num_features[:-1], num_features[1:])])
    def forward(self, x):
        """
        Input:
            x:  input data (N, num_features[0])

            returns: output data (N, num_features[-1])
        """
        for layer, norm, act in zip(self.layers, self.norms, self.acts):
            x = act(norm(layer(x)))
        return x
    
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.InstanceNorm1d(out_channels, affine=True)
        self.act = nn.PReLU(num_parameters=out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x

class MyGRU(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.gru = nn.GRU(*args, **kwargs)
    
    def forward(self, x):
        x = self.gru(x)[0]
        return x

class ChannelSelfAttention(nn.Module):
    def __init__(self, F, dim_head,n_heads):
        super(ChannelSelfAttention, self).__init__()
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.n_heads=n_heads
        self.head_dim_all=self.dim_head*self.n_heads
        self.qkv = nn.Linear(F, self.head_dim_all*3, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(self.head_dim_all, F)
        self.norm = nn.LayerNorm([F,])

    def forward(self, x):
        # x: (B, T', C, F')
        B, T, C, F = x.shape
        x = self.norm(x)

        qkv = self.qkv(x)  # (B, T', C, 3 * head_dim_all)
        q, k, v = qkv.chunk(3, dim=-1)  # 每个 (B, T', C, head_dim_all)

        # 拆分多头: (B, T', C, n_heads, dim_head) -> (B, T', C, n_heads, dim_head)
        q = q.view(B, T, C, self.n_heads, self.dim_head).permute(0, 1, 3, 2, 4)  # (B, T', n_heads, C, dim_head)
        k = k.view(B, T, C, self.n_heads, self.dim_head).permute(0, 1, 3, 2, 4)  # (B, T', n_heads, C, dim_head)
        v = v.view(B, T, C, self.n_heads, self.dim_head).permute(0, 1, 3, 2, 4)  # (B, T', n_heads, C, dim_head)

        # 注意力计算: (B, T', n_heads, C, C)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.softmax(attn)

        # 计算注意力加权值 (B, T', n_heads, C, dim_head)
        out = attn @ v  

        # 合并多头: (B, T', n_heads, C, dim_head) -> (B, T', C, head_dim_all)
        out = out.permute(0, 1, 3, 2, 4).contiguous().view(B, T, C, self.head_dim_all)

        # 通过输出投影
        out = self.proj(out)  # (B, T', C, F')

        return out


class selector(nn.Module):
    def __init__(self,features,channels,n_heads):
        super(selector,self).__init__()
        self.feedforward1=Feedforward(features)
        # self.feedforward1 = nn.Linear(features[0], features[1])
        self.conv=nn.Sequential(
            ConvBlock(features[-1],features[-1]),
            ConvBlock(features[-1],features[-1]),
            ConvBlock(features[-1],features[-1]),
        )
        self.gru1 = nn.Sequential(
            nn.LayerNorm([features[-1],]),
            MyGRU(input_size=features[-1],hidden_size=features[-1]*3//2,num_layers=1, batch_first=True,bidirectional=True),
            nn.Linear(int(features[-1] *3//2 * 2), features[-1]),
        )
        
        self.gru2 = nn.Sequential(
            nn.LayerNorm([features[-1],]),
            MyGRU(input_size=features[-1],hidden_size=features[-1]*3//2,num_layers=1, batch_first=True,bidirectional=True),
            nn.Linear(int(features[-1] *3//2 * 2), features[-1]),
        )
        self.feedforward2=nn.Linear(features[-1]*2, 1)
        self.channel_attention=ChannelSelfAttention(F=features[-1],dim_head=features[-1],n_heads=n_heads)
        
        
        self.max_pool = nn.AdaptiveMaxPool1d(1)
    def forward(self,x):
        # x: [B,C,T,F]
        x = self.feedforward1(x) # [B,C,T,F']
        size = x.shape 
        x = torch.flatten(x, start_dim=0, end_dim=1) # [B*C,T,F']
        x = x.permute(0,2,1)  #[B*C,F',T]
        x = self.conv(x)    # [B*C,F',T']
        x = x.permute(0,2,1) # [B*C,T',F']
        x = self.gru1(x)
        x = x.unflatten(0, (size[0:2])) # [B,C,T',F']
        x = x.permute(0,2,1,3)  # [B,T',C,F']

        x = self.channel_attention(x) + x #[B,T',C,F']
        x = x.permute(0,2,1,3).flatten(start_dim=0,end_dim=1) #[B*C,T',F']
        x = self.gru2(x)    #[B*C,T',F']
        x = x.unflatten(0, (size[0:2])) #[B,C,T',F']
        x = torch.cat([x, x.mean(dim=1, keepdim=True).expand_as(x)], dim=-1)
        x = x.mean(dim=-2)  #[B,C,2*F']
        x = self.feedforward2(x).squeeze(-1) #[B,C]
        return x # [B, C]
    
if __name__=='__main__':
    selectnet=selector(features=[100,50],T=50,T0=50,channels=6)
    a=torch.randn((2,6,30,100))
    x=selectnet(a)
    print(x.shape)