import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
import pdb
from torchvision import transforms, datasets
import torch
from util import TwoCropTransform, AverageMeter
import argparse

def plot_images(images, labels, opt,normalize = True):

    n_images = len(images)

    rows = int(np.sqrt(n_images))
    cols = int(np.sqrt(n_images))

    fig = plt.figure(figsize = (15, 15))

    for i in range(rows*cols):

        ax = fig.add_subplot(rows, cols, i+1)
        
        image = images[i]

        if normalize:
            image = normalize_image(image)

        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        label = opt.classes[labels[i]]
        ax.set_title(label)
        ax.axis('off')
        # 获取当前日期和时间
        
    current_datetime = datetime.datetime.now()
    formatted_datetime = current_datetime.strftime("%Y%m%d_%H%M%S")
    
    if not os.path.exists("./data/input_display"):
        os.makedirs("./data/input_display")

    fig_display = f"./data/input_display/{formatted_datetime}_data_visualization.png"
    fig.savefig(fig_display)
    plt.close(fig) 
        
        
def check_label_img(train_data, opt):
    pdb.set_trace()
    N_IMAGES = 36
    images, labels = zip(*[(image[0], label) for image, label in 
                            [train_data[i] for i in range(N_IMAGES)]])
    plot_images(images, labels, opt, normalize = True)
    
def normalize_image(image):
    image_min = image.min()
    image_max = image.max()
    image.clamp_(min = image_min, max = image_max)
    image.add_(-image_min).div_(image_max - image_min + 1e-5)
    return image  


def set_loader(opt):
    # construct data loader
    if opt.dataset == 'cifar10':
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
    elif opt.dataset == 'cifar100':
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
    elif opt.dataset == 'path':
        mean = eval(opt.mean)
        std = eval(opt.std)
    else:
        raise ValueError('dataset not supported: {}'.format(opt.dataset))
    normalize = transforms.Normalize(mean=mean, std=std)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=opt.size, scale=(0.2, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    if opt.dataset == 'cifar10':
        train_dataset = datasets.CIFAR10(root=opt.data_folder,
                                         transform=TwoCropTransform(train_transform),
                                         download=False)
    elif opt.dataset == 'cifar100':
        train_dataset = datasets.CIFAR100(root=opt.data_folder,
                                          transform=TwoCropTransform(train_transform),
                                          download=True)
    elif opt.dataset == 'path':
        train_dataset = datasets.ImageFolder(root=opt.data_folder,
                                            transform=TwoCropTransform(train_transform))
    else:
        raise ValueError(opt.dataset)

    train_sampler = None
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=opt.batch_size, shuffle=(train_sampler is None)
        , pin_memory=True, sampler=train_sampler)

    check_label_img(train_dataset, opt)
    return train_loader

def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--print_freq', type=int, default=10,
                help='print frequency')
    parser.add_argument('--batch_size', type=int, default=256,
                help='batch_size')


    # model dataset
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--dataset', type=str, default='cifar10',help='dataset')
    parser.add_argument('--mean', type=str, help='mean of dataset in path in form of str tuple')
    parser.add_argument('--std', type=str, help='std of dataset in path in form of str tuple')
    parser.add_argument('--data_folder', type=str, default="/dataset/cifar", help='path to custom dataset')
    parser.add_argument('--size', type=int, default=32, help='parameter for RandomResizedCrop')
    parser.add_argument('--classes', type=str, default=None, help='parameter for RandomResizedCrop')

    opt = parser.parse_args()
    if opt.data_folder is None:
        opt.data_folder = './datasets/'
    cifar10_classes = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]
    print(cifar10_classes)
    opt.classes = cifar10_classes
    return opt
    
def main():
    opt = parse_option()
    pdb.set_trace()
    set_loader(opt)

if __name__=="__main__":
    main()