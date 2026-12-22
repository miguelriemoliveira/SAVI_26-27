#!/usr/bin/env python3
# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import argparse
import os
import signal
from colorama import Fore
from matplotlib import pyplot as plt
import torch
import torch.nn.functional as F

from dataset import Dataset, class_names, tensorToImage
from model import ModelFullyConnected
from trainer import Trainer

def main():

    # ----------------------------------
    # Initial configuration
    # ----------------------------------
    parser = argparse.ArgumentParser()

    # Miscellaneous arguments
    parser.add_argument("-dp", "--dataset_path", required=False, type=str,
                        default=os.path.expanduser("~/datasets/animals"),
                        help="Path to dataset folder.")
    parser.add_argument("-bs", "--batch_size", required=False, type=int,
                        default=64)
    parser.add_argument("-lr", "--learning_rate", required=False, type=float,
                        default=0.001)
    parser.add_argument("-me", "--max_epochs", required=False, type=int,
                        default=20)
    
    params = vars(parser.parse_args())

    # ----------------------------------
    # Dataset creation
    # ----------------------------------
    train_dataset = Dataset(params['dataset_path'], 'train')
    validation_dataset = Dataset(params['dataset_path'], 'validation')

    # ----------------------------------
    # Model creation
    # ----------------------------------
    model = ModelFullyConnected()

    # ----------------------------------
    # test run an image through the network
    # ----------------------------------
    # image_tensor, label_tensor = train_dataset.__getitem__(87)

    # # to make sure we have size 1x3x64x64 we do and unsqueeze
    # image_tensor = image_tensor.unsqueeze(0)

    # logits = model.forward(image_tensor)
    # print('\nlogits = ' + str(logits))

    # # now we convert the logits into probabilities using the softmax
    # probabilities = F.softmax(logits)
    # print('\nprobabilities = ' + str(probabilities))
    # print('\nSum of probabilities = ' + str(probabilities.sum().item()))

    # # From the probabilites to the predicted category
    # predicted_index = probabilities.argmax(dim=1).item()
    # print('\npredicted_index = ' + str(predicted_index))

    # predicted_label = class_names[predicted_index]
    # print('\npredicted_label = ' + str(predicted_label))

    # ----------------------------------
    # Model training 
    # ----------------------------------
    trainer = Trainer(model, train_dataset, validation_dataset, params)

    trainer.train()

    plt.pause(0)



# Call the main function if this code is called as a script
if __name__ == "__main__":
    main()
