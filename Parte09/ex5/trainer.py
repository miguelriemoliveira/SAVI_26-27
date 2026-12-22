# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import os

from matplotlib import pyplot as plt
import numpy as np
import seaborn
import torch.nn as nn
import torch.nn.functional as F
import torch

from dataset import class_names

class Trainer():
    """
    A class trainer implements the training of a model
    """

    def __init__(self, model, train_dataset, validation_dataset, test_dataset, params):

        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.params = params

        # create the data loader for the train dataset
        self.train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=params['batch_size'],
            shuffle=True
        )

        # create the data loader for the validation dataset
        self.validation_loader = torch.utils.data.DataLoader(
            dataset=validation_dataset,
            batch_size=params['batch_size'],
            shuffle=False
        )

        # create the data loader for the validation dataset
        self.test_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=params['batch_size'],
            shuffle=False
        )


        # Setup loss function
        self.loss = nn.CrossEntropyLoss() # receives the logits, and applies softmax internally

        # Define optimizer
        self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                          lr = params['learning_rate'])

        # Initialize the losses lists
        self.train_losses = []
        self.validation_losses = []
        self.best_validation_epoch = None


    def train(self):

        print('\n\nStarting train')

        # iterate epochs ...
        for epoch_idx in range(self.params['max_epochs']):
            print('Epoch ' + str(epoch_idx))


            # ----------------------------------------------
            # Training -------------------------------------
            # ----------------------------------------------
            self.model.train() # training mode

            # iterate the training batches
            batch_losses = []
            for batch_idx, (image_tensor, label_tensor)  in enumerate(self.train_loader):

                # print('Training batch ' + str(batch_idx) + ' of ' + str(len(self.train_loader)))
                # print('label_tensor = ' + str(label_tensor))

                # Run prediction
                predicted_logits = self.model.forward(image_tensor)

                #Compute loss
                batch_loss = self.loss(predicted_logits, label_tensor)
                batch_losses.append(batch_loss.item())

                # Update model
                self.optimizer.zero_grad() # reset gradients from previous batches
                batch_loss.backward()
                self.optimizer.step()

            # End of the training for this epoch
            train_loss_for_epoch = sum(batch_losses) / len(batch_losses)

            # update the train losses list
            self.train_losses.append(train_loss_for_epoch)

            # ----------------------------------------------
            # Validation -----------------------------------
            # ----------------------------------------------
            self.model.eval() # evaluation mode

            # iterate the training batches
            batch_losses = []
            for batch_idx, (image_tensor, label_tensor)  in enumerate(self.validation_loader):

                # Run prediction
                predicted_logits = self.model.forward(image_tensor)

                #Compute loss
                batch_loss = self.loss(predicted_logits, label_tensor)
                batch_losses.append(batch_loss.item())

            # End of the training for this epoch
            validation_loss_for_epoch = sum(batch_losses) / len(batch_losses)

            # update the validation losses list
            self.validation_losses.append(validation_loss_for_epoch)

            # Compute the best  epoch ( where the validation loss was smaller)
            self.best_validation_epoch = [idx for idx, x in enumerate(self.validation_losses) if x == min(self.validation_losses)][0]

            # Final report -----------------------------
            print('End of epoch ' + str(epoch_idx) + \
                  '\ntraning_loss=' + str(train_loss_for_epoch) + \
                  '\nvalidation_loss=' + str(validation_loss_for_epoch))

            # save checkpoint
            self.saveCheckpoints(epoch_idx)

            # draw
            self.draw()

    def saveCheckpoints(self, epoch_idx):

        d = {'model_name': 'model',
              'epoch_idx': epoch_idx, 'model_state_dict': self.model.state_dict()}
        torch.save(d, os.path.join(self.params['experiment_path']  , 'checkpoint.pt'))

        # This current epoch is the best so far, save to best checkpoint
        if (len(self.validation_losses) - 1) == self.best_validation_epoch: 
            d = {'model_name': 'model',
                'epoch_idx': epoch_idx, 'model_state_dict': self.model.state_dict()}
            torch.save(d, os.path.join(self.params['experiment_path']  , 'best_checkpoint.pt'))


    def draw(self):

        # Setup figure
        plt.figure(1)
        plt.clf()
        plt.title('Loss vs Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')

        # Setup axes
        axis = plt.gca()
        axis.set_xlim([0, self.params['max_epochs']-1])
        axis.set_ylim([0, 3]) # may have to be adjusted
        axis.locator_params(axis='x', integer=True)

        # Draw train curve
        xs = list(range(0,len(self.train_losses)))
        ys = self.train_losses
        plt.plot(xs, ys, 'b-')

        # Draw validation curve
        xs = list(range(0,len(self.validation_losses)))
        ys = self.validation_losses
        plt.plot(xs, ys, 'r-')

        # Draw best validation epoch
        xs = [self.best_validation_epoch, self.best_validation_epoch]
        ys = [0, 3]
        plt.plot(xs, ys, 'y--')

        plt.legend(['Train', 'Validation', 'Best checkpoint'], loc='upper left')

        # Save fig
        plt.savefig(os.path.join(self.params['experiment_path'], 'training.png'))

        plt.pause(0.01) # gives some time to render the drawing



    def evaluate(self):

        # ------------------------------------------
        # Compute a list of labels and predictiosn
        # ------------------------------------------
        self.model.eval() # evaluation mode
        self.labels = []
        self.predictions = []

        # iterate the test batches
        batch_losses = []
        for batch_idx, (image_tensor, label_tensor)  in enumerate(self.test_loader):


            # Extend the ground tryth labels
            self.labels.extend(label_tensor.tolist())

            # Run prediction
            predicted_logits = self.model.forward(image_tensor)
            predicted_probabilities = F.softmax(predicted_logits)
            predicted_index = predicted_probabilities.argmax(dim=1).tolist()

            # expand the predictions list with all the predicted_indexes of the batch
            self.predictions.extend(predicted_index)

        print('labels=' + str(self.labels))
        print('predictions=' + str(self.predictions))

        # ------------------------------------------
        # Create the confusion matrix
        # ------------------------------------------
        num_labels = len(class_names) # 5 animals, can be not hardcoded

        confusion_matrix = np.zeros((5,5), dtype=int)
        for label, prediction in zip(self.labels, self.predictions):
            confusion_matrix[label,prediction] += 1

        print('Confusion Matrix=\n' +str(confusion_matrix))

        # ------------------------------------------
        # Plot the confusion matrix
        # ------------------------------------------
        plt.figure(2, figsize=(8, 7))
        plt.clf()  # clear the previous confusion matrix, if there is one
        seaborn.heatmap(confusion_matrix,
                        annot=True,  # write the values in the cells
                        fmt='d',  # values are integers
                        cmap='Blues',
                        cbar=True,
                        xticklabels=class_names,
                        yticklabels=class_names)

        plt.title('Confusion Matrix', fontsize=16)
        plt.xlabel('Predicted classes', fontsize=14)
        plt.ylabel('True classes', fontsize=14)
        plt.xticks(rotation=45, ha='right', fontsize=12)
        plt.yticks(rotation=0, fontsize=12)
        plt.tight_layout()

        plt.savefig(os.path.join(self.params['experiment_path'], 'confusion_matrix.png'))




