import torch.nn as nn

def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1),
                         nn.BatchNorm2d(c_out),
                         nn.ReLU(),
                         nn.MaxPool2d(kernel_size=2, stride=2))

class gda_classifier(nn.Module):
    def __init__(self):
        super(gda_classifier, self).__init__()

        self.encoder = nn.Sequential(block(3, 32),
                                     block(32, 64),
                                     block(64, 128),
                                     block(128, 256), nn.AdaptiveAvgPool2d((1, 1)),nn.Flatten()) # embedding size = 256
        
        self.classifier = self.classifier = nn.Sequential(nn.LazyLinear(128), nn.ReLU(),
                                            nn.LazyLinear(128), nn.ReLU(), nn.LazyLinear(64), nn.ReLU(),nn.LazyLinear(1), nn.Sigmoid())
        
    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x