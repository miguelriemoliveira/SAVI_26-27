# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA

import torch.nn as nn
import torch.nn.functional as F
import torch


class Trainer():
    """
    A class trainer implements the training of a model
    """

    def __init__(self, model, train_dataset, validation_dataset, params):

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

        # Setup loss function
        self.loss = nn.CrossEntropyLoss() # receives the logits, and applies softmax internally

        # Define optimizer
        self.optimizer = torch.optim.Adam(params=self.model.parameters(),
                                          lr = params['learning_rate'])

        # Initialize the losses lists
        self.train_losses = []
        self.validation_losses = []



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

            print('End of epoch ' + str(epoch_idx) + '\ntraning_loss=' + str(train_loss_for_epoch))
