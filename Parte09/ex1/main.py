#!/usr/bin/env python3
# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import argparse
import os
import signal
from colorama import Fore
from matplotlib import pyplot as plt
import torch

from dataset import Dataset, class_names, tensorToImage


def main():

    # ----------------------------------
    # Initial configuration
    # ----------------------------------
    parser = argparse.ArgumentParser()

    # Miscellaneous arguments
    parser.add_argument("-dp", "--dataset_path", required=False, type=str,
                        default=os.path.expanduser("~/datasets/animals"),
                        help="Path to dataset folder.")
    params = vars(parser.parse_args())


    # ----------------------------------
    # Dataset creation
    # ----------------------------------
    train_dataset = Dataset(params['dataset_path'], 'train')
    validation_dataset = Dataset(params['dataset_path'], 'validation')

    # ----------------------------------
    # test by running a getitem function
    # ----------------------------------
    image_tensor, label_tensor = train_dataset.__getitem__(87)

    image = tensorToImage(image_tensor)

    # from matplotlib import pyplot as plt
    plt.figure()
    plt.imshow(image)
    plt.axis('off')
    plt.show()






# Call the main function if this code is called as a script
if __name__ == "__main__":
    main()
