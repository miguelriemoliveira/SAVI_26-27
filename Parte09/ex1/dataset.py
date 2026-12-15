# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import glob
import os
import random
from PIL import Image
import torch
from torchvision import transforms

class_names = ['chicken', 'cat', 'dog', 'horse', 'elephant']

def cropSquare(image):

    w, h = image.size
    side = min(w,h)
    
    # top left corner of the squeare in the image
    x1 = round((w-side)/2)
    y1 = round((h-side)/2)

    x2 = x1 + side
    y2 = y1 + side

    image_cropped = image.crop((x1,y1,x2,y2))

    return image_cropped

def imageToTensor(image):
    # define transorm to use later in get index
    mean = 0.5
    std = 0.5
    image_to_tensor_transforms = transforms.Compose([
            transforms.Resize((64,64)), # resize to fixed size 64x64
            transforms.ToTensor(), # values from 0-255 to values from 0-1
            transforms.Normalize([mean,mean,mean], [std,std,std])
    ])

    return image_to_tensor_transforms(image)

def tensorToImage(tensor):
    # defin the invers transfor
    mean = 0.5
    std = 0.5
    inv_mean = -mean/std
    inv_std = 1 / std

    tensor_image_transforms = transforms.Compose([
            transforms.Normalize([inv_mean,inv_mean,inv_mean], [inv_std,inv_std,inv_std]),
            transforms.ToPILImage()
    ])

    return tensor_image_transforms(tensor)


class Dataset(torch.utils.data.Dataset):
    """
    For building a dataset class from pytorch we always need 3 methods implemented:
        __init__
        __len__: returns the number of examples in the dataset
        __getitem__: returns one example in tensor format along with its label
    """

    def __init__(self, dataset_path, dataset_type):

        self.dataset_path = dataset_path
        self.dataset_type = dataset_type

        # ------------------------------------------
        # get a list of all the images per class and create a list of examples
        # ------------------------------------------
        self.examples = []

        for class_idx, class_name in enumerate(class_names):

            class_path = os.path.join(self.dataset_path, class_name)
            image_filenames = glob.glob(class_path + '/*.jpg')

            # print('class ' + class_name + ' has images:\n ' + str(image_filenames))
            # print('class_path ' + class_path)

            # create examples from the images in this folder
            for image_filename in image_filenames:
                d = {'image_filename': image_filename, 'label_index': class_idx}
                self.examples.append(d) # aapend the example to the list of examples

        # print(examples)
        # shufling is important to ensure that the examples are evenly split over the classes
        random.Random(0).shuffle(self.examples)

        # ------------------------------------------
        # Split into train, validation and test parts 70,20,10%
        # ------------------------------------------

        total_examples = len(self.examples)
        num_train = round(0.7 * total_examples)
        num_validation = round(0.2 * total_examples)

        if self.dataset_type == 'train':
            self.examples = self.examples[:num_train] # get only the first 70% of examples
        elif self.dataset_type == 'validation':
            self.examples = self.examples[num_train:num_train+num_validation] # get only the first 70% of examples
        elif self.dataset_type == 'test':
            self.examples = self.examples[num_train+num_validation:] # get only the first 70% of examples
        else:
            print('Unknown dataset_type ' + dataset_type)
            exit(0)

        print('Read dataset on path ' + self.dataset_path + ' with type ' + \
              self.dataset_type  + ' with ' + str(len(self.examples)) + ' examples.')

        
 
    def __len__(self):
        return len(self.examples)
 
    def __getitem__(self, index):

        example = self.examples[index] # getting the example index

        #Load the image from the image_filename
        image = Image.open(example['image_filename']).convert('RGB') 

        # first crop a square to avoid aspect ratio distortion
        cropped_image = cropSquare(image)

        # just for debug
        # from matplotlib import pyplot as plt
        # plt.figure()
        # plt.imshow(cropped_image)
        # plt.axis('off')
        # plt.show()

        # convert image to tensor
        image_tensor = imageToTensor(cropped_image)
        
        # Get teh label also in tensor format
        label_tensor = torch.tensor(example['label_index'], dtype=torch.long)

        return image_tensor, label_tensor