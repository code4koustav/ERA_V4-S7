import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class SeparableConv2d(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size=1,stride=1,padding=0,dilation=1,bias=False):
        super(SeparableConv2d,self).__init__()

        self.conv1 = nn.Conv2d(in_channels,in_channels,kernel_size,stride,padding,dilation,groups=in_channels,bias=bias)
        self.pointwise = nn.Conv2d(in_channels,out_channels,1,1,0,1,1,bias=bias)
    
    def forward(self,x):
        x = self.conv1(x)
        x = self.pointwise(x)
        return x


class CIFAR10_Network(nn.Module):

    def __init__(self, dropout_value=0):
        super(CIFAR10_Network, self).__init__()
        # Input Block 
        self.inpblock = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(dropout_value),
        )

        # C1
        self.convblock1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(dropout_value),
        )

        self.convblock2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Dropout(dropout_value),
        )

        # TRANSITION BLOCK 1 T1
        self.transitionblock1 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=(1, 1), padding=0, bias=False),
        )

        self.convblock3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), padding=0, bias=False, dilation=2),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(dropout_value),
        ) # input_size = 32x32x3, output_size = 32x32x16, RF = 3x3

        # CONVOLUTION BLOCK 2 C2
        self.convblock4 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=62, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(62),
            nn.Dropout(dropout_value),
        )

        self.convblock5 = nn.Sequential(
            nn.Conv2d(in_channels=62, out_channels=72, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(72),
            nn.Dropout(dropout_value),
        )

        # TRANSITION BLOCK 2 T2
        self.transitionblock2 = nn.Sequential(
            nn.Conv2d(in_channels=72, out_channels=32, kernel_size=(1, 1), padding=0, bias=False),
        ) 

        self.convblock6 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), padding=0, bias=False, dilation=2),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(dropout_value)
        ) 

        # CONVOLUTION BLOCK 3 C3
        self.convblock7 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Dropout(dropout_value),

            SeparableConv2d(in_channels=64, out_channels=84, kernel_size=1, stride=1, padding=1, dilation=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(84),
            nn.Dropout(dropout_value),

            nn.Conv2d(in_channels=84, out_channels=84, kernel_size=(3, 3), padding=0, bias=False, dilation=2),
            nn.ReLU(),
            nn.BatchNorm2d(84),
            nn.Dropout(dropout_value)
        )

        # OUTPUT BLOCK 
        self.output = nn.Sequential(
            nn.AvgPool2d(kernel_size=20),
            nn.Conv2d(in_channels=84, out_channels=10, kernel_size=(1, 1), padding=0, bias=False)
        ) 

        self.dropout = nn.Dropout(dropout_value)


    def forward(self, x):
        x = self.inpblock(x)
        z = self.convblock1(x)
        z = self.convblock2(z)
        z = self.transitionblock1(z)
        z = F.relu(z)
        z = self.convblock3(z)

        y = self.convblock4(z)
        y = self.convblock5(y)
        y = self.transitionblock2(y)
        y = F.relu(y)
        y = self.convblock6(y)

        y = self.convblock7(y)
        y = self.output(y)
        y = y.view(-1, 10)

        return F.log_softmax(y, dim=-1)