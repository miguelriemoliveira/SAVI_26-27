# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import torch.nn as nn
import torch.nn.functional as F

from dataset import class_names


class ModelFullyConnected(nn.Module):
    """
    In a model class we need to implement the foolowing methiods:

    __init__ : where the model architecture is defined
    forward: that runds an image through the model and outputs the result
    """

    def __init__(self):
        super(ModelFullyConnected, self).__init__() # call constructor of the superclass

        # ----------------------------------
        # Model architecture 
        # ----------------------------------
        num_channels = 3
        image_height = 64
        image_width = 64
        num_outputs = 5 # 5 are teh logits of the 5 classes 

        self.fc1 = nn.Linear(num_channels * image_height * image_width, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 5) # output layer

        print('Model initialized with ' + str(self.getNumberOfParameters()/1000000) + ' million params')

    def getNumberOfParameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


    def forward(self, image_tensor, debug=False):

        print('Forward called ... ') if debug else None

        print('Input tensor size ' + str(image_tensor.size())) if debug else None

        x = image_tensor.view(image_tensor.size(0), -1) # changes from 3x64x64 to 12228

        print('After view tensor size ' + str(x.size())) if debug else None

        x = F.relu(self.fc1(x))
        print('After fc1 tensor size ' + str(x.size())) if debug else None

        x = F.relu(self.fc2(x))
        print('After fc2 tensor size ' + str(x.size())) if debug else None

        x = self.fc3(x)
        print('After fc3 tensor size ' + str(x.size())) if debug else None

        return x # these are the logits


class ModelConvNet(nn.Module):
    """
    In a model class we need to implement the foolowing methiods:

    __init__ : where the model architecture is defined
    forward: that runds an image through the model and outputs the result
    """

    def __init__(self):
        super(ModelConvNet, self).__init__() # call constructor of the superclass

        # ----------------------------------
        # Model architecture 
        # ----------------------------------
        num_outputs = len(class_names)  # one output for each animal

        # First convolutional block:
        # Input image: 3x64x64. The padding keeps the size of the image, the pooling halves it
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output of pool1: 32x32x32

        # Second convolutional block:
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output of pool2: 64x16x16

        # Third convolutional block:
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output of pool3: 128x8x8

        # Fully connected layers
        # The output of the last pooling layer needs to be flattened: 128x8x8=8192 features
        self.fc1 = nn.Linear(128 * 8 * 8, 128)  # First fully connected layer
        self.dropout = nn.Dropout(0.5)  # Turns off half of the neurons, only while training
        self.fc2 = nn.Linear(128, num_outputs)  # Output layer

        print('Model initialized with ' + str(self.getNumberOfParameters()/1000000) + ' million params')

    def getNumberOfParameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


    def forward(self, image_tensor, debug=False):

        print('Forward called ... ') if debug else None

        print('Input tensor size ' + str(image_tensor.size())) if debug else None

        # Apply first convolutional block
        x = self.pool1(F.relu(self.conv1(image_tensor)))
        print('After conv1 + pool1 x.size = ' + str(x.size())) if debug else None

        # Apply second convolutional block
        x = self.pool2(F.relu(self.conv2(x)))
        print('After conv2 + pool2 x.size = ' + str(x.size())) if debug else None

        # Apply third convolutional block
        x = self.pool3(F.relu(self.conv3(x)))
        print('After conv3 + pool3 x.size = ' + str(x.size())) if debug else None

        # Flatten the feature maps for the fully connected layers
        x = x.view(x.size(0), -1)
        print('After view x.size = ' + str(x.size())) if debug else None

        # Apply fully connected layers
        x = self.dropout(F.relu(self.fc1(x)))
        print('After fc1 x.size = ' + str(x.size())) if debug else None

        x = self.fc2(x)  # the outputs are the logits, there is no softmax here
        print('Final output fc2 x.size = ' + str(x.size())) if debug else None


        return x # these are the logits
