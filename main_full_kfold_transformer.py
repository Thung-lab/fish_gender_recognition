import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler
import torch.utils.data as Data

import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models

import matplotlib.pyplot as plt
import numpy as np

import copy
from collections import namedtuple
import os
import random
import shutil
import time
import pdb
import logging
import datetime

# from data.load_data_from_txt import dataload
from data.load_data_from_txt_erasing_kfold_transformer import fish_dataset_kfold, fish_test_dataset, collate_fn
from metrics.plot import plot_lr_finder

from metrics.metrics import calculate_top1_accuracy

from torch.utils.tensorboard import SummaryWriter
# from data.plot import plot_lr_scheduler
from sklearn.model_selection import KFold

import pytz
import datetime

from metrics.metrics import  metrics_calc, record_txt

from models.SupContrast.networks.resnet_big import SupConResNet
from models.SupContrast.losses import SupConLoss
import torchvision.models as models

from transformers import ViTForImageClassification



# set random seeds
def set_seed(SEED=1234):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

# freeze all parameters except the last fully connected layer
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for name, param in model.named_parameters():
            if 'fc' in name:  # if name == 'fc.weight' or name == 'fc.bias':
                param.requires_grad = True
            else:
                param.requires_grad = False
    return model


def set_parameters_vit_grad(model):
    """
    Set requires_grad for the ViT backbone of the model.
    
    Parameters:
    - model (torch.nn.Module): The model.
    """

    for param in model.vit.parameters():
        param.requires_grad = False  # Freeze ViT backbone

    for param in model.classifier.parameters():
        param.requires_grad = True  # Unfreeze classifier (MLP head)

    return model


def set_last_conv_layer_grad(model, feature_extracting):
    """
    Set requires_grad for the last convolutional layer of the model.
    
    Parameters:
    - model (torch.nn.Module): The model.
    - feature_extracting (bool): If True, only the last convolutional layer's parameters will have requires_grad=True.
    """
    if feature_extracting:
        # Identify the last convolutional layer
        last_conv_layer = None
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv_layer = module  # Keep updating to the latest Conv2d module found

        if last_conv_layer is not None:
            # Set requires_grad=True for the last convolutional layer
            for param in last_conv_layer.parameters():
                param.requires_grad = True

        # Set requires_grad=False for all other parameters
        for name, param in model.named_parameters():
            if param.requires_grad is not True:
                param.requires_grad = False
    else:
        # Set requires_grad=True for all parameters if not feature extracting
        for param in model.parameters():
            param.requires_grad = True
    
    return model
    
def set_last_conv_and_fc_grad(model, feature_extracting):
    """
    Set requires_grad for the last block in layer4 and the FC layer of a ResNet model.
    
    Parameters:
    - model (torch.nn.Module): The ResNet model.
    - feature_extracting (bool): If True, only the last block of layer4 and the FC layer's parameters will have requires_grad=True.
    """
    if feature_extracting == "FC_Conv":
        # Step 1: Unfreeze the last block in layer4
        if hasattr(model, 'layer4'):
            # Unfreeze the last block of layer4
            last_block = model.layer4[-1]
            for param in last_block.parameters():
                param.requires_grad = True

        # Step 2: Unfreeze the fully connected (FC) layer
        if hasattr(model, 'fc'):
            for param in model.fc.parameters():
                param.requires_grad = True

        # Step 3: Freeze all other parameters
        for name, param in model.named_parameters():
            if name.startswith('fc') or name.startswith('layer4'):
                continue  # Keep these unfreezed

            param.requires_grad = False
    
    elif feature_extracting == "Conv":
        last_layer = model.layer4[-1][-1]  # 获取 layer4 最后一个 block 的最后一层
        for param in last_layer.parameters():
            param.requires_grad = True

        for name, param in model.named_parameters():
            if param not in last_layer.parameters():
                param.requires_grad = False
    

    elif feature_extracting == "FC":
        # Unfreeze only the FC layer
        if hasattr(model, 'fc'):
            for param in model.fc.parameters():
                param.requires_grad = True

        # Freeze all other parameters
        for name, param in model.named_parameters():
            if param not in model.fc.parameters():
                param.requires_grad = False

    else:
        # If not feature extracting, freeze all parameters
        for param in model.parameters():
            param.requires_grad = False





def train(model, iterator, optimizer, criterion, scheduler, device, epoch, writer):
    epoch_loss = 0
    epoch_acc_1 = 0

    model.train()

    for i, batch in enumerate(iterator):
        # Extract pixel_values and labels from the batch (which is a dictionary)
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()

        # Forward pass: feed pixel_values into the model
        outputs = model(pixel_values)  # Model expects pixel_values, not x
        y_pred = outputs.logits  # Model's output logits

        # Calculate loss
        loss = criterion(y_pred, labels)

        # Calculate accuracy (for example, top-1 accuracy)
        acc_1 = calculate_top1_accuracy(y_pred, labels)

        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging with TensorBoard
        writer.add_scalar('loss_train', loss.item(), (epoch) * len(iterator) + i)
        writer.add_scalar('acc_train', acc_1, (epoch) * len(iterator) + i)

        # Accumulate loss and accuracy for the epoch
        epoch_loss += loss.item()
        epoch_acc_1 += acc_1.item()

    # Calculate average loss and accuracy for the epoch
    epoch_loss /= len(iterator)
    epoch_acc_1 /= len(iterator)

    return epoch_loss, epoch_acc_1




def evaluate(model, iterator, criterion, device, epoch, writer):
    epoch_loss = 0
    epoch_acc_1 = 0

    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(iterator):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["label"].to(device)
            
            outputs = model(pixel_values)  # Model expects pixel_values
            logits = outputs.logits  # Extract logits

            loss = criterion(logits, labels)
            acc_1 = calculate_top1_accuracy(logits, labels)

            writer.add_scalar('loss_val', loss.item(), (epoch) * len(iterator) + i)
            writer.add_scalar('acc_val', acc_1.item(), (epoch) * len(iterator) + i)

            epoch_loss += loss.item()
            epoch_acc_1 += acc_1.item()

    epoch_loss /= len(iterator)
    epoch_acc_1 /= len(iterator)

    return epoch_loss, epoch_acc_1


def test(model, iterator, device):
    total_acc_1 = 0
    total_overall_recall = 0
    total_overall_precision = 0
    total_f1_score = 0
    num_classes = 2

    all_y_pred = []
    all_y = []

    model.eval()

    with torch.no_grad():
        for batch in iterator:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["label"].to(device)

            outputs = model(pixel_values)  # Forward pass
            logits = outputs.logits  # Extract logits

            # Apply softmax to get probabilities
            softmax = nn.Softmax(dim=1)
            y_pred = softmax(logits)

            all_y_pred.append(y_pred)
            all_y.append(labels)

    all_y_pred = torch.cat(all_y_pred)
    all_y = torch.cat(all_y)

    # Calculate metrics
    acc_1 = calculate_top1_accuracy(all_y_pred, all_y)
    print(f'Accuracy (Top-1): {acc_1}')

    accuracy, overall_precision, overall_recall, f1_scores, overall_f1 = metrics_calc(
        all_y_pred.cpu(), all_y.cpu(), num_classes
    )

    metric_result = (accuracy, overall_precision, overall_recall, f1_scores, overall_f1)
    return metric_result


def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

# def datatime():
#     current_datetime = datetime.datetime.now()
#     formatted_datetime = current_datetime.strftime("%Y%m%d_%H_%M_%S")
#     return formatted_datetime

def datatime(timezone = 'America/Los_Angeles'):
    # Define the time zone
    pacific_tz = pytz.timezone(timezone)
    
    # Get the current time in the specified time zone
    current_datetime = datetime.datetime.now(pacific_tz)
    
    # Format the datetime object into a string
    formatted_datetime = current_datetime.strftime("%Y%m%d_%H_%M_%S")
    
    return formatted_datetime


def create_log(name_key='train', datatime = "", path='./log'):
    
    key_list = ['train','test']

    # create log
    if name_key not in key_list:
        print(f'{name_key} is not included in {key_list}')                            
    if name_key == 'train':
        log_file_name = f"{path}/{name_key}/{datatime}_{name_key}.log"
        if not os.path.exists(os.path.dirname(log_file_name)):
            os.makedirs(os.path.dirname(log_file_name))
        logging.basicConfig(filename= log_file_name, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        writer = SummaryWriter(f'{path}/tensorboard/{datatime}')

        return writer
    
    elif name_key == 'test':
        log_file_name = path.replace(".pt",".log")
        if not os.path.exists(os.path.dirname(log_file_name)):
            os.makedirs(os.path.dirname(log_file_name))
        logging.basicConfig()   
        # logging.basicConfig(filename= log_file_name, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        print(f'test_log:{log_file_name}')
        return 0

def create_model(phase_flag = "train"):
    # model
    pretrained = True if  phase_flag == "train" else False  
    # model = models.resnet34(pretrained) #resnet34, resnet50
    model = models.resnet50(pretrained)
    model.fc = nn.Linear(model.fc.in_features, out_features=2, bias = True)
    # print(model)
    return model

def Supcon_model():
    model = SupConResNet(name="resnet50", head='mlp', feat_dim=2)
    criterion = SupConLoss(temperature=0.07)
    return model, criterion

def load_trained_model_weights(weight_path, model):
    model = torch.load(weight_path)
    #trained_weights = torch.load(weight_path)['state_dict']
    #model.load_state_dict(trained_weights)
    return model
    


def train_hyper_params():
    # hyper params
    set_seed(SEED=1234)
    BATCH_SIZE = 16 # 64
    # BATCH_SIZE = 8 # 64, 128 256
    num_epochs = 50 #50  # 100 200, 1000
    START_LR = 1e-3 #1e-4 # 1e-4 1e-5 1e-3
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    return BATCH_SIZE,num_epochs,START_LR, device



def Trainer(train_val_path):

    BATCH_SIZE,num_epochs,START_LR, device = train_hyper_params()
    phase_flag = "train"
    best_valid_loss = float('inf')
    valid_acc_best = 0
    train_acc_best = 0
    formatted_datetime = datatime()

    # 创建KFold迭代器
    k = 5  # 你想要的折数
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    train_val_data = fish_dataset_kfold(train_val_path, formatted_datetime)


    # load model

    # model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=2)
    # model.classifier = torch.nn.Linear(in_features=768, out_features=2)     # Manually adjust the classifier head
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=2, ignore_mismatched_sizes=True)
    
    
    # create loss function
    criterion = nn.CrossEntropyLoss()

    # transfer to GPU
    print(f"device:{device}")
    model = model.to(device)
    criterion = criterion.to(device)

    # optim
    optimizer = optim.Adam(model.parameters(), lr = START_LR)
    model = set_parameters_vit_grad(model)

    # num_epoch training
    STEPS_PER_EPOCH = round(k*len(open(train_val_path).readlines())/BATCH_SIZE)
    # STEPS_PER_EPOCH = round(len(open(train_val_path).readlines())/BATCH_SIZE)
    TOTAL_STEPS = num_epochs * STEPS_PER_EPOCH

    MAX_LRS = [p['lr'] for p in optimizer.param_groups]

    scheduler = lr_scheduler.OneCycleLR(optimizer,
                                        max_lr = MAX_LRS,
                                        total_steps = TOTAL_STEPS)


    # save_lr_path = f'./curves/recog_fish_gender_model_{formatted_datetime}/lr_{formatted_datetime}.jpg'
    # # save_loss_path = f'./curves/recog_fish_gender_model_{formatted_datetime}/loss_{formatted_datetime}.csv'
    # if not os.path.exists(os.path.dirname(save_weights_path)):
    #             os.makedirs(os.path.dirname(save_weights_path))
    # plot_lr_scheduler(optimizer, scheduler, epochs=num_epochs, save_dir=os.path.dirname(save_lr_path))


    # set log

    writer = create_log(name_key=phase_flag, datatime = formatted_datetime, path='./log')

    for epoch in range(num_epochs):
        
        start_time = time.monotonic()

        valid_acc_current_sum = 0
        train_acc_current_sum = 0
        train_loss_current_sum = 0
        valid_loss_current_sum = 0

        # 使用交叉验证训练
        for train_index, test_index in kf.split(train_val_data):
            
            train_dataset = torch.utils.data.Subset(train_val_data, train_index)
            test_dataset = torch.utils.data.Subset(train_val_data, test_index)

            # train_iterator, valid_iterator, test_iterator =   dataload(train_path, val_path, test_path, BATCH_SIZE = BATCH_SIZE)
            train_iterator = Data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
            valid_iterator = Data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

            train_loss, train_acc_current_split = train(model, train_iterator, optimizer, criterion, scheduler, device, epoch, writer)
            valid_loss, valid_acc_current_split = evaluate(model, valid_iterator, criterion, device, epoch, writer)
            
            train_loss_current_sum += train_loss
            valid_loss_current_sum += valid_loss

            train_acc_current_sum += train_acc_current_split
            valid_acc_current_sum += valid_acc_current_split
        
        train_loss_current = train_loss_current_sum /k
        valid_loss_current = valid_loss_current_sum /k

        train_acc_current = train_acc_current_sum /k
        valid_acc_current = valid_acc_current_sum /k

        if valid_acc_current > valid_acc_best:
                valid_acc_best = valid_acc_current
                state = {
                    'state_dict': model.state_dict(),
                    'valid_acc_best': valid_acc_current,
                    'train_acc':train_acc_current,
                    'cur_epoch': epoch,
                    'num_epochs': num_epochs
                }
                # save_weights_path = f'./weights/recog_fish_gender_model_{formatted_datetime}/best_acc.pt'
                save_weights_path = f'./weights/{formatted_datetime}/best_acc.pt'
                if not os.path.exists(os.path.dirname(save_weights_path)):
                    os.makedirs(os.path.dirname(save_weights_path))
                torch.save(state, save_weights_path)
                # torch.save(model, 'model_best_acc.pth')

        # elif train_acc_current > train_acc_best:
        #         valid_acc_best = valid_acc_current
        #         state = {
        #             'state_dict': model.state_dict(),
        #             'valid_acc_best': valid_acc_current,
        #             'train_acc':train_acc_current,
        #             'cur_epoch': epoch,
        #             'num_epochs': num_epochs
        #         }
        #         save_weights_path = f'./weights/recog_fish_gender_model_{formatted_datetime}/recog_fish_gender_model_{formatted_datetime}_val.pt'
        #         if not os.path.exists(os.path.dirname(save_weights_path)):
        #             os.makedirs(os.path.dirname(save_weights_path))
        #         torch.save(state, save_weights_path)

        if (epoch + 1) == num_epochs:
            state = {
                    'state_dict': model.state_dict(),
                    'valid_acc_best': valid_acc_current,
                    'train_acc':train_acc_current,
                    'cur_epoch': epoch,
                    'num_epochs': num_epochs
                }
            #  define the path and filename to save the model
            save_weights_path = f'./weights/{formatted_datetime}/last.pt'
            if not os.path.exists(os.path.dirname(save_weights_path)):
                os.makedirs(os.path.dirname(save_weights_path))
            torch.save(state, save_weights_path)
            # torch.save(model, 'model_last.pth')
            
        end_time = time.monotonic()

        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        

        print(f'Epoch: {epoch+1:02}/{num_epochs} | Time: {epoch_mins}m {epoch_secs}s')
        print(f'    Train Loss: {train_loss_current:.3f} | Train Acc: {train_acc_current*100:6.2f}%')
        print(f'    Valid Loss: {valid_loss_current:.3f} | Valid Acc: {valid_acc_current*100:6.2f}%')

        
        # 添加日志
        logging.info(f"Epoch [{epoch+1}/{num_epochs}] - Train_loss: {train_loss:.3f} - Valid_loss: {valid_loss:.3f} \
                    -Train Acc: {train_acc_current*100:6.2f}% -Valid Acc:{valid_acc_current*100:6.2f}% ")
            


def Tester(data_path, weights_dir_path, save_test_path):
    
    BATCH_SIZE,num_epochs,START_LR, device = train_hyper_params()

    phase_flag = "test"
    
    test_data = fish_test_dataset(data_path)
    test_iterator = Data.DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    ## load model with trained weights
    weights_path = os.path.join("weights", weights_dir_path, "best_acc.pt")
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", num_labels=2, ignore_mismatched_sizes=True)
    model.load_state_dict(torch.load(weights_path)['state_dict'])


    model = model.to(device)
    model.eval()
    print(model)

    # for parameter in model.parameters():
    #     parameter.requires_grad = False
    
    # pdb.set_trace()
    metric_result = test(model, test_iterator, device)
    
    # 配置日志格式
    # writer = create_log(name_key=phase_flag, path = weights_path.replace('weights', 'log/test'))
    # logging.info(f"valid_acc:{torch.load(weights_path)['valid_acc_best']*100:6.2f}%")
    # logging.info(f"train_acc:{torch.load(weights_path)['train_acc']*100:6.2f}%")

    # record txt
    record_txt(metric_result, weights_path, save_test_path)

    

import argparse

def main(args):
    # Data loading based on data_flag argument
    if args.data_txt == "phase_3":
        train_val_path = "data/txt_path_phase3/train_val_data.txt"
        test_path = "/workspace/data/txt_path_phase3/test_data.txt"
    elif args.data_txt == "phase_1":
        train_val_path = "data/txt_path_phase1/train_val_data.txt"
        test_path = "data/txt_path_phase1/test_data.txt"
    elif args.data_txt == "phase_2":
        train_val_path = "data/txt_path_phase2/train_val_data.txt"
        test_path = "data/txt_path_phase2/test_data.txt"
    elif args.data_txt == "txt_path_full":
        train_val_path = "data/txt_path_full/train_val_data.txt"
        test_path = "data/txt_path_full/test_data.txt"

    else:
        raise ValueError(f"Unknown data_flag: {args.data_flag}")

    # Train or test mode based on mode_flag argument
    if args.process == "train":
        print("Training mode")
        Trainer(train_val_path)
    elif args.process == "test":
        print("Testing mode")
        # Ensure weight_path is provided in test mode
        if not args.weight_path:
            raise ValueError("weight_path must be provided in test mode")
        
        weights_dir_path = args.weight_path
        save_test_path = "log/test/" + weights_dir_path.split("/")[-1] + ".log"
        Tester(test_path, weights_dir_path, save_test_path)
    else:
        raise ValueError(f"Unknown mode_flag: {args.mode_flag}")

def args_parse():
    parser = argparse.ArgumentParser(description="Train or test the model")
    parser.add_argument("--data_txt", type=str, required=True, help="Data flag (e.g., phase_1, phase_2, phase_3)")
    parser.add_argument("--process", type=str, required=True, help="Process flag (train or test)")
    parser.add_argument("--weight_path", type=str, default=None, help="Path to the model weights for testing")
    return parser.parse_args()


if __name__ == "__main__":

    args = args_parse()
    main(args)

