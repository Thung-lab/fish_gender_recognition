import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from prototree.prototree import ProtoTree
from util.log import Log
from features.resnet_features import resnet18_features, resnet34_features, resnet50_features, resnet50_features_inat, resnet101_features, resnet152_features
from features.densenet_features import densenet121_features, densenet161_features, densenet169_features, densenet201_features
from features.vgg_features import vgg11_features, vgg11_bn_features, vgg13_features, vgg13_bn_features, vgg16_features, vgg16_bn_features,vgg19_features, vgg19_bn_features
from features.modern_backbone_features import efficientnet_b0_features, convnext_tiny_features

# from features.vit_features import vit_base_features


base_architecture_to_features = {'resnet18': resnet18_features,
                                 'resnet34': resnet34_features,
                                 'resnet50': resnet50_features,
                                 'resnet50_inat': resnet50_features_inat,
                                 'resnet101': resnet101_features,
                                 'resnet152': resnet152_features,
                                 'densenet121': densenet121_features,
                                 'densenet161': densenet161_features,
                                 'densenet169': densenet169_features,
                                 'densenet201': densenet201_features,
                                 'vgg11': vgg11_features,
                                 'vgg11_bn': vgg11_bn_features,
                                 'vgg13': vgg13_features,
                                 'vgg13_bn': vgg13_bn_features,
                                 'vgg16': vgg16_features,
                                 'vgg16_bn': vgg16_bn_features,
                                 'vgg19': vgg19_features,
                                 'vgg19_bn': vgg19_bn_features,
                                 'efficientnet_b0': efficientnet_b0_features,
                                 'convnext_tiny': convnext_tiny_features}

def adapt_first_conv_in_channels(backbone: nn.Module, in_channels: int) -> None:
    """
    Expand the first RGB conv to `in_channels` (e.g. 4 for RGB+mask concat).
    Copies ImageNet weights for the first 3 channels; extra channels are zero-init.
    """
    if in_channels == 3:
        return

    old: nn.Conv2d
    stem_parent = None  # module whose attribute we replace; None => backbone.features[0] only
    stem_attr = None  # (index,) or attr name for Conv2dNormActivation inner conv

    if hasattr(backbone, "conv1") and isinstance(backbone.conv1, nn.Conv2d):
        old = backbone.conv1
    elif hasattr(backbone, "features") and isinstance(backbone.features, nn.Sequential):
        first = backbone.features[0]
        if isinstance(first, nn.Conv2d):
            old = first
        elif isinstance(first, nn.Module) and isinstance(first[0], nn.Conv2d):
            # torchvision Conv2dNormActivation (EfficientNet stem): replace inner conv
            old = first[0]
            stem_parent = first
            stem_attr = 0
        else:
            raise NotImplementedError(
                f"Expected features[0] to be Conv2d or Conv2dNormActivation; got {type(first)}"
            )
    else:
        raise NotImplementedError(
            f"4+ channel input is only implemented for supported backbones; got {type(backbone)}"
        )

    if old.in_channels == in_channels:
        return

    new_conv = nn.Conv2d(
        in_channels,
        old.out_channels,
        old.kernel_size,
        old.stride,
        old.padding,
        bias=(old.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old.weight
        if in_channels > 3:
            nn.init.zeros_(new_conv.weight[:, 3:])
        if old.bias is not None:
            new_conv.bias.copy_(old.bias)

    if hasattr(backbone, "conv1") and backbone.conv1 is old:
        backbone.conv1 = new_conv
    elif stem_parent is not None:
        stem_parent[stem_attr] = new_conv  # type: ignore[index]
    else:
        backbone.features[0] = new_conv


"""
    Create network with pretrained features and 1x1 convolutional layer

"""
def get_network(num_in_channels: int, args: argparse.Namespace):
    # Define a conv net for estimating the probabilities at each decision node
    features = base_architecture_to_features[args.net](pretrained=not args.disable_pretrained)
    adapt_first_conv_in_channels(features, num_in_channels)
    features_name = str(features).upper()
    if features_name.startswith('VGG') or features_name.startswith('RES'):
        first_add_on_layer_in_channels = \
            [i for i in features.modules() if isinstance(i, nn.Conv2d)][-1].out_channels
    elif features_name.startswith('DENSE'):
        first_add_on_layer_in_channels = \
            [i for i in features.modules() if isinstance(i, nn.BatchNorm2d)][-1].num_features
    elif features_name.startswith('EFFICIENT') or features_name.startswith('CONVNEXT'):
        first_add_on_layer_in_channels = \
            [i for i in features.modules() if isinstance(i, nn.Conv2d)][-1].out_channels
    else:
        raise Exception('other base base_architecture NOT implemented')
    
    add_on_layers = nn.Sequential(
                    nn.Conv2d(in_channels=first_add_on_layer_in_channels, out_channels=args.num_features, kernel_size=1, bias=False),
                    nn.Sigmoid()
                    ) 
    return features, add_on_layers

# def get_network_vit(num_in_channels: int, args: argparse.Namespace):
#     # Initialize the ViT model and feature extractor
#     model, feature_extractor = vit_base_features(pretrained=True)
#     first_add_on_layer_in_channels  = model.config.hidden_size
#     add_on_layers = nn.Sequential(
#                 nn.Conv2d(in_channels=first_add_on_layer_in_channels, out_channels=args.num_features, kernel_size=1, bias=False),
#                 nn.Sigmoid()
#                 ) 
#     return model,feature_extractor, add_on_layers

def _apply_last_conv_then_prototree_requires_grad(
    tree: ProtoTree, epoch: int, args: argparse.Namespace, log: Log
) -> None:
    """
    Phase 1 (epoch <= freeze_epochs): train only ResNet layer4.2; ProtoTree heads frozen.
    Phase 2 (epoch > freeze_epochs): full backbone frozen; train ProtoTree only (same as prototree-only mode).
    """
    if args.freeze_epochs <= 0:
        if epoch == 1:
            log.log_message(
                "\n[schedule_last_conv_then_prototree] freeze_epochs<=0: only ProtoTree phase (backbone frozen)"
            )
        for p in tree._net.parameters():
            p.requires_grad = False
        for p in tree._add_on.parameters():
            p.requires_grad = True
        for p in tree.prototype_layer.parameters():
            p.requires_grad = True
        if args.disable_derivative_free_leaf_optim:
            for name, p in tree.named_parameters():
                if 'dist_params' in name:
                    p.requires_grad = True
        return

    if epoch <= args.freeze_epochs:
        if epoch == 1:
            log.log_message(
                "\n[schedule_last_conv_then_prototree] Phase 1: train ResNet50 layer4.2 only; ProtoTree heads frozen"
            )
        for name, p in tree._net.named_parameters():
            p.requires_grad = 'layer4.2' in name
        for p in tree._add_on.parameters():
            p.requires_grad = False
        for p in tree.prototype_layer.parameters():
            p.requires_grad = False
        if args.disable_derivative_free_leaf_optim:
            for name, p in tree.named_parameters():
                if 'dist_params' in name:
                    p.requires_grad = False
    else:
        if epoch == args.freeze_epochs + 1:
            log.log_message(
                "\n[schedule_last_conv_then_prototree] Phase 2: backbone frozen; train ProtoTree (add-on, prototypes"
                + (", leaf dist" if args.disable_derivative_free_leaf_optim else "")
                + ")"
            )
        for p in tree._net.parameters():
            p.requires_grad = False
        for p in tree._add_on.parameters():
            p.requires_grad = True
        for p in tree.prototype_layer.parameters():
            p.requires_grad = True
        if args.disable_derivative_free_leaf_optim:
            for name, p in tree.named_parameters():
                if 'dist_params' in name:
                    p.requires_grad = True


def freeze(tree: ProtoTree, epoch: int, params_to_freeze: list, params_to_train: list, args: argparse.Namespace, log: Log):
    if getattr(args, 'schedule_last_conv_then_prototree', False) and (
        'resnet50' in args.net or 'resnet50_inat' in args.net
    ):
        _apply_last_conv_then_prototree_requires_grad(tree, epoch, args, log)
        return

    if args.freeze_epochs > 0 and params_to_freeze:
        if epoch == 1:
            log.log_message("\nNetwork frozen")
            for parameter in params_to_freeze:
                parameter.requires_grad = False
        elif epoch == args.freeze_epochs + 1:
            log.log_message("\nNetwork unfrozen")
            for parameter in params_to_freeze:
                parameter.requires_grad = True

